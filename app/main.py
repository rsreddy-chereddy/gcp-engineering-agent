"""FastAPI web chat for the engineering agent: streaming (SSE) + JSON APIs, threads, memories, approvals."""
import asyncio
import json
import logging
import secrets
import shutil
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, Response, StreamingResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.audit import audit
from app.auth import require_user, require_user_rate_limited
from app.config import get_settings
from app.graph import AgentRuntime, agent_runtime, thread_key
from app.runner import history_items, pending_interrupts, stream_turn
from app.tools.agent import list_memories, memory_namespace, threads_namespace
from app.tools.workspace import cleanup_workspaces
from app.voice import MAX_AUDIO_BYTES, spoken_part, stt_provider, synthesize, transcribe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("agent")
STATIC_DIR = Path(__file__).parent / "static"
THREAD_ID = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=16_000)
    thread_id: str | None = Field(default=None, pattern=THREAD_ID)
    voice: bool = False  # spoken input: the agent leads with a short, speakable answer


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(pattern=THREAD_ID)
    approved: bool
    reason: str = Field(default="", max_length=1000)


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    tool_activity: list[dict]
    pending_approval: dict | None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def create_app(llm: BaseChatModel | None = None) -> FastAPI:
    locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def janitor(root: Path, ttl_hours: int):
        while True:
            removed = await asyncio.to_thread(cleanup_workspaces, root, ttl_hours)
            if removed:
                log.info("Removed %d stale workspaces", removed)
            await asyncio.sleep(3600)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        settings.workspace_root.mkdir(parents=True, exist_ok=True)
        async with agent_runtime(settings, llm) as rt:
            app.state.rt = rt
            task = asyncio.create_task(janitor(settings.workspace_root, settings.workspace_ttl_hours))
            log.info("Agent ready: model=%s tools=%d approval=%s",
                     settings.llm_model, len(rt.tool_names), sorted(rt.approval_tools))
            yield
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="GCP Engineering Agent", version="3.0.0", lifespan=lifespan)

    def runtime(request: Request) -> AgentRuntime:
        return request.app.state.rt

    def graph_config(user: str, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_key(user, thread_id), "user": user},
                "recursion_limit": get_settings().max_agent_steps}

    async def has_pending(rt: AgentRuntime, user: str, thread_id: str) -> bool:
        return bool(pending_interrupts(await rt.graph.aget_state(graph_config(user, thread_id))))

    async def turn_events(rt: AgentRuntime, user: str, thread_id: str, graph_input) -> AsyncIterator[tuple[str, dict]]:
        config = graph_config(user, thread_id)
        lock = locks[config["configurable"]["thread_id"]]
        if lock.locked():
            yield "error", {"status": 409, "detail": "This conversation is already running a turn."}
            return
        async with lock:
            yield "start", {"thread_id": thread_id}
            try:
                async for event in stream_turn(rt.graph, graph_input, config):
                    yield event
            except Exception as exc:
                log.exception("Agent run failed for thread %s", config["configurable"]["thread_id"])
                yield "error", {"status": 502, "detail": f"Agent run failed ({type(exc).__name__}). See server logs."}
            finally:
                if meta := await rt.store.aget(threads_namespace(user), thread_id):
                    await rt.store.aput(threads_namespace(user), thread_id, {**meta.value, "updated": _now()})

    async def start_chat(rt: AgentRuntime, user: str, body: ChatRequest):
        thread_id = body.thread_id or secrets.token_urlsafe(12)
        if await has_pending(rt, user, thread_id):
            raise HTTPException(409, "An action is waiting for approval. Approve or reject it first.")
        if not await rt.store.aget(threads_namespace(user), thread_id):
            title = body.message.strip().splitlines()[0][:80]
            meta = {"title": title, "created": _now(), "updated": _now()}
            await rt.store.aput(threads_namespace(user), thread_id, meta)
        audit("chat", user=user, thread=thread_key(user, thread_id), chars=len(body.message))
        graph_input = {"messages": [HumanMessage(body.message)], "user": user, "voice": body.voice}
        return thread_id, turn_events(rt, user, thread_id, graph_input)

    async def start_approval(rt: AgentRuntime, user: str, body: ApprovalRequest):
        if not await has_pending(rt, user, body.thread_id):
            raise HTTPException(409, "Nothing is waiting for approval in this thread.")
        audit("approval", user=user, thread=thread_key(user, body.thread_id),
              approved=body.approved, reason=body.reason)
        resume = Command(resume={"approved": body.approved, "reason": body.reason})
        return body.thread_id, turn_events(rt, user, body.thread_id, resume)

    def sse(events: AsyncIterator[tuple[str, dict]]) -> StreamingResponse:
        async def body():
            async for event, data in events:
                yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"
        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def collect(thread_id: str, events: AsyncIterator[tuple[str, dict]]) -> ChatResponse:
        replies, activity, pending = [], [], None
        async for event, data in events:
            if event == "message":
                replies.append(data["text"])
            elif event == "tool_end":
                activity.append({"tool": data["name"], "status": data["status"], "preview": data["preview"][:300]})
            elif event == "approval":
                pending = data
            elif event == "error":
                raise HTTPException(data["status"], data["detail"])
        return ChatResponse(thread_id=thread_id, reply=replies[-1] if replies else "",
                            tool_activity=activity, pending_approval=pending)

    # ------------------------------------------------------------------ pages & config

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    async def ui_config(request: Request, user: str = Depends(require_user)):
        s, rt = get_settings(), runtime(request)
        return {"user": user, "model": s.llm_model, "repos": s.github_allowed_repos, "project": s.gcp_project,
                "tools": rt.tool_names, "approval_tools": sorted(rt.approval_tools),
                "voice": {"stt": stt_provider(s), "tts": s.voice_tts_provider, "language": s.voice_language}}

    # ------------------------------------------------------------------ agent turns

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request, user: str = Depends(require_user_rate_limited)):
        return await collect(*await start_chat(runtime(request), user, body))

    @app.post("/api/chat/stream")
    async def chat_stream(body: ChatRequest, request: Request, user: str = Depends(require_user_rate_limited)):
        _, events = await start_chat(runtime(request), user, body)
        return sse(events)

    @app.post("/api/approve", response_model=ChatResponse)
    async def approve(body: ApprovalRequest, request: Request, user: str = Depends(require_user_rate_limited)):
        return await collect(*await start_approval(runtime(request), user, body))

    @app.post("/api/approve/stream")
    async def approve_stream(body: ApprovalRequest, request: Request, user: str = Depends(require_user_rate_limited)):
        _, events = await start_approval(runtime(request), user, body)
        return sse(events)

    # ------------------------------------------------------------------ voice

    @app.post("/api/voice/transcribe")
    async def voice_transcribe(request: Request, user: str = Depends(require_user_rate_limited)):
        """Body: raw audio (e.g. audio/webm from MediaRecorder). Returns {"text": ...}."""
        s = get_settings()
        if stt_provider(s) != "groq":
            raise HTTPException(404, "Server-side transcription is not enabled.")
        if int(request.headers.get("content-length") or 0) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "Recording too long.")
        audio = await request.body()
        if not audio:
            raise HTTPException(400, "Empty recording.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "Recording too long.")
        try:
            text = await transcribe(audio, request.headers.get("content-type", "audio/webm"), s,
                                    hint=", ".join(s.github_allowed_repos))
        except Exception as exc:
            log.exception("Transcription failed")
            raise HTTPException(502, f"Transcription failed ({type(exc).__name__}).") from None
        audit("voice_transcribe", user=user, bytes=len(audio), chars=len(text))
        return {"text": text}

    @app.post("/api/voice/speak")
    async def voice_speak(body: SpeakRequest, user: str = Depends(require_user_rate_limited)):
        """Returns MP3 audio of the speakable part of an agent reply."""
        s = get_settings()
        if s.voice_tts_provider != "google":
            raise HTTPException(404, "Server-side speech is not enabled.")
        text = spoken_part(body.text)
        if not text:
            raise HTTPException(400, "Nothing to speak.")
        try:
            audio = await synthesize(text, s)
        except Exception as exc:
            log.exception("Speech synthesis failed")
            raise HTTPException(502, f"Speech synthesis failed ({type(exc).__name__}).") from None
        return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ threads

    @app.get("/api/threads")
    async def list_threads(request: Request, user: str = Depends(require_user)):
        items = await runtime(request).store.asearch(threads_namespace(user), limit=200)
        rows = [{"thread_id": i.key, "title": i.value.get("title", ""), "updated": i.value.get("updated", "")}
                for i in items]
        return sorted(rows, key=lambda r: r["updated"], reverse=True)

    @app.get("/api/threads/{thread_id}")
    async def get_thread(request: Request, thread_id: str = PathParam(pattern=THREAD_ID),
                         user: str = Depends(require_user)):
        rt = runtime(request)
        meta = await rt.store.aget(threads_namespace(user), thread_id)
        if not meta:
            raise HTTPException(404, "Thread not found.")
        state = await rt.graph.aget_state(graph_config(user, thread_id))
        pending = pending_interrupts(state)
        return {"thread_id": thread_id, "title": meta.value.get("title", ""),
                "items": history_items(state.values.get("messages", [])),
                "pending_approval": pending[0] if pending else None}

    @app.delete("/api/threads/{thread_id}")
    async def delete_thread(request: Request, thread_id: str = PathParam(pattern=THREAD_ID),
                            user: str = Depends(require_user)):
        rt, key = runtime(request), thread_key(user, thread_id)
        await rt.store.adelete(threads_namespace(user), thread_id)
        await rt.checkpointer.adelete_thread(key)
        shutil.rmtree(get_settings().workspace_root / key, ignore_errors=True)
        audit("delete_thread", user=user, thread=key)
        return {"deleted": thread_id}

    # ------------------------------------------------------------------ memories

    @app.get("/api/memories")
    async def get_memories(request: Request, user: str = Depends(require_user)):
        return await list_memories(runtime(request).store, user)

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(request: Request, memory_id: str = PathParam(pattern=r"^[a-f0-9]{1,32}$"),
                            user: str = Depends(require_user)):
        await runtime(request).store.adelete(memory_namespace(user), memory_id)
        audit("delete_memory", user=user, memory=memory_id)
        return {"deleted": memory_id}

    return app


app = create_app()
