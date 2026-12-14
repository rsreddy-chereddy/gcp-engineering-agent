"""Run one agent turn as a stream of UI events. Shared by the SSE endpoint, the JSON endpoint and the CLI.

Events: token {text} · message {text} · tool_start {id,name,args} · tool_end {id,name,status,preview}
        · approval {tool_calls} · done {}
"""
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, HumanMessage, ToolMessage

from app.security import redact


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")


def pending_interrupts(state) -> list[dict]:
    return [i.value for task in state.tasks for i in task.interrupts]


async def stream_turn(graph, graph_input, config: dict) -> AsyncIterator[tuple[str, dict]]:
    async for mode, chunk in graph.astream(graph_input, config, stream_mode=["messages", "updates"]):
        if mode == "messages":
            msg, meta = chunk
            if meta.get("langgraph_node") == "agent" and isinstance(msg, AIMessageChunk):
                if text := text_of(msg.content):
                    yield "token", {"text": text}
            continue
        for node, update in chunk.items():
            if node == "__interrupt__" or not isinstance(update, dict):
                continue
            for msg in update.get("messages", []):
                if isinstance(msg, AIMessage):
                    if (text := text_of(msg.content)).strip():
                        yield "message", {"text": redact(text)}
                    for call in msg.tool_calls:
                        yield "tool_start", {"id": call["id"], "name": call["name"], "args": call["args"]}
                elif isinstance(msg, ToolMessage):
                    yield "tool_end", {
                        "id": msg.tool_call_id, "name": msg.name, "status": msg.status,
                        "preview": text_of(msg.content)[:2000],
                    }
    state = await graph.aget_state(config)
    if pending := pending_interrupts(state):
        yield "approval", pending[0]
    yield "done", {}


def history_items(messages: list[AnyMessage]) -> list[dict]:
    """Flatten checkpointed messages into what the chat UI renders."""
    items = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            items.append({"role": "user", "text": text_of(msg.content)})
        elif isinstance(msg, AIMessage):
            if (text := text_of(msg.content)).strip():
                items.append({"role": "assistant", "text": redact(text)})
            items += [{"role": "tool_call", "id": c["id"], "name": c["name"], "args": c["args"]}
                      for c in msg.tool_calls]
        elif isinstance(msg, ToolMessage):
            items.append({"role": "tool_result", "id": msg.tool_call_id, "name": msg.name,
                          "status": msg.status, "preview": text_of(msg.content)[:2000]})
    return items
