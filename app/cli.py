"""Terminal interface to the same agent (same tools, approvals, memory and persistence as the web app).

    python -m app.cli                 # new conversation
    python -m app.cli my-thread-id    # resume a conversation (requires DATABASE_URL to survive restarts)
"""
import asyncio
import getpass
import json
import secrets
import sys
from collections.abc import Callable

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.config import get_settings
from app.graph import AgentRuntime, agent_runtime, thread_key
from app.runner import stream_turn

DIM, BOLD, YELLOW, RESET = "\033[2m", "\033[1m", "\033[33m", "\033[0m"


async def chat_loop(rt: AgentRuntime, user: str, thread_id: str,
                    read: Callable[[str], str] = input, write: Callable[[str], None] = print) -> None:
    config = {"configurable": {"thread_id": thread_key(user, thread_id), "user": user},
              "recursion_limit": rt.settings.max_agent_steps}
    write(f"{BOLD}Engineering agent{RESET} · {rt.settings.llm_model} · thread {thread_id} · 'exit' to quit")
    while True:
        try:
            text = (await asyncio.to_thread(read, "\nyou> ")).strip()
        except EOFError:
            return
        if text.lower() in {"exit", "quit"}:
            return
        if not text:
            continue
        graph_input = {"messages": [HumanMessage(text)], "user": user}
        while graph_input is not None:
            pending = None
            async for event, data in stream_turn(rt.graph, graph_input, config):
                if event == "message":
                    write(f"\nagent> {data['text']}")
                elif event == "tool_start":
                    write(f"{DIM}  → {data['name']}({json.dumps(data['args'])[:200]}){RESET}")
                elif event == "tool_end":
                    write(f"{DIM}  ← {data['name']} [{data['status']}] {data['preview'][:200]!r}{RESET}")
                elif event == "approval":
                    pending = data
            graph_input = None
            if pending:
                for call in pending["tool_calls"]:
                    write(f"{YELLOW}Approval needed: {call['name']}\n{json.dumps(call['args'], indent=2)}{RESET}")
                answer = (await asyncio.to_thread(read, "approve? [y/N or reason to reject] ")).strip()
                approved = answer.lower() in {"y", "yes"}
                graph_input = Command(resume={"approved": approved, "reason": "" if approved else answer})


async def main() -> None:
    thread_id = sys.argv[1] if len(sys.argv) > 1 else secrets.token_urlsafe(8)
    async with agent_runtime(get_settings()) as rt:
        await chat_loop(rt, getpass.getuser(), thread_id)


if __name__ == "__main__":
    asyncio.run(main())
