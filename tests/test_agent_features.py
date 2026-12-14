"""Planning, memory, code-review sub-agent, streaming, threads, user isolation and the CLI."""
import asyncio

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.config import get_settings
from app.graph import agent_runtime, compact_history
from app.main import create_app
from app.tools.agent import update_plan
from tests.conftest import TEST_TOKEN, ScriptedChatModel, parse_sse, tool_call

AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}


def test_compact_history_shrinks_only_old_tool_output():
    big = "x" * 5000
    msgs = [HumanMessage("hi"), ToolMessage(big, tool_call_id="1"), ToolMessage(big, tool_call_id="2")]
    out = compact_history(msgs, keep_recent=1)
    assert "compacted, 5000 chars" in out[1].content and len(out[1].content) < 500
    assert out[2].content == big and msgs[1].content == big  # recent kept, originals untouched


def test_update_plan_renders_checklist():
    out = update_plan.invoke({"steps": [{"step": "Clone repo", "status": "done"}, {"step": "Fix bug"}]})
    assert out == "Plan:\n[x] Clone repo\n[ ] Fix bug"


def test_memory_saved_listed_injected_and_deleted():
    llm = ScriptedChatModel(responses=[
        tool_call("save_memory", {"content": "widgets: run tests with make test", "topic": "widgets"}),
        AIMessage(content="Noted."),
        AIMessage(content="Hi again."),
    ])
    with TestClient(create_app(llm=llm)) as c:
        c.post("/api/chat", json={"message": "remember this"}, headers=AUTH)
        memories = c.get("/api/memories", headers=AUTH).json()
        assert [m["content"] for m in memories] == ["widgets: run tests with make test"]

        c.post("/api/chat", json={"message": "new conversation"}, headers=AUTH)
        system_prompt = llm.seen[-1][0].content
        assert f"[{memories[0]['id']}] (widgets) widgets: run tests with make test" in system_prompt

        c.delete(f"/api/memories/{memories[0]['id']}", headers=AUTH)
        assert c.get("/api/memories", headers=AUTH).json() == []


def test_code_review_subagent_reviews_the_diff(remote_repo):
    llm = ScriptedChatModel(responses=[
        tool_call("clone_repository", {"repo": "acme/widgets"}, "c1"),
        tool_call("replace_in_file", {"path": "calc.py", "old_text": "a - b", "new_text": "a + b"}, "c2"),
        tool_call("request_code_review", {"focus": "fix add"}, "c3"),
        AIMessage(content="[nit] add a docstring. Verdict: APPROVE"),  # the reviewer's answer
        AIMessage(content="Reviewer approved."),
    ])
    with TestClient(create_app(llm=llm)) as c:
        body = c.post("/api/chat", json={"message": "fix add and review"}, headers=AUTH).json()
    review = body["tool_activity"][-1]
    assert review["tool"] == "request_code_review" and "Verdict: APPROVE" in review["preview"]
    reviewer_input = llm.seen[3]
    assert reviewer_input[0].content.startswith("You are a strict senior code reviewer")
    assert "+    return a + b" in reviewer_input[1].content
    assert body["reply"] == "Reviewer approved."


def test_streaming_events(remote_repo):
    llm = ScriptedChatModel(responses=[
        tool_call("clone_repository", {"repo": "acme/widgets"}),
        AIMessage(content="Cloned."),
    ])
    with TestClient(create_app(llm=llm)) as c:
        r = c.post("/api/chat/stream", json={"message": "clone", "thread_id": "s1"}, headers=AUTH)
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "start" and kinds[-1] == "done"
    assert ("tool_start", "clone_repository") in [(e, d.get("name")) for e, d in events]
    tool_end = next(d for e, d in events if e == "tool_end")
    assert tool_end["status"] == "success" and "Cloned acme/widgets" in tool_end["preview"]
    assert ("message", {"text": "Cloned."}) in events


def test_streaming_approval_round_trip():
    llm = ScriptedChatModel(responses=[
        tool_call("run_command", {"command": "pytest"}),
        AIMessage(content="Tests ran."),
    ])
    with TestClient(create_app(llm=llm)) as c:
        first = parse_sse(c.post("/api/chat/stream", json={"message": "test", "thread_id": "s2"}, headers=AUTH).text)
        approval = next(d for e, d in first if e == "approval")
        assert approval["tool_calls"][0]["name"] == "run_command"

        second = parse_sse(c.post("/api/approve/stream", json={"thread_id": "s2", "approved": True},
                                  headers=AUTH).text)
    assert next(d for e, d in second if e == "tool_end")["name"] == "run_command"
    assert ("message", {"text": "Tests ran."}) in second
    assert "approval" not in [e for e, _ in second]


def test_threads_list_history_and_delete():
    llm = ScriptedChatModel(responses=[AIMessage(content="Hello!")])
    with TestClient(create_app(llm=llm)) as c:
        c.post("/api/chat", json={"message": "Investigate flaky tests\nmore detail", "thread_id": "h1"}, headers=AUTH)
        threads = c.get("/api/threads", headers=AUTH).json()
        assert threads[0]["thread_id"] == "h1" and threads[0]["title"] == "Investigate flaky tests"

        history = c.get("/api/threads/h1", headers=AUTH).json()
        assert [i["role"] for i in history["items"]] == ["user", "assistant"]
        assert history["items"][1]["text"] == "Hello!" and history["pending_approval"] is None

        assert c.delete("/api/threads/h1", headers=AUTH).status_code == 200
        assert c.get("/api/threads/h1", headers=AUTH).status_code == 404
        assert c.get("/api/threads", headers=AUTH).json() == []


def test_threads_are_isolated_between_users(monkeypatch):
    from app import auth

    monkeypatch.setenv("TRUST_IAP", "true")
    monkeypatch.setenv("IAP_AUDIENCE", "/projects/1/locations/r/services/s")
    get_settings.cache_clear()
    monkeypatch.setattr(auth, "_verify_iap", lambda assertion, audience: assertion)  # assertion == email

    alice = {"x-goog-iap-jwt-assertion": "alice@example.com"}
    bob = {"x-goog-iap-jwt-assertion": "bob@example.com"}
    llm = ScriptedChatModel(responses=[AIMessage(content="secret plan"), AIMessage(content="hi bob")])
    with TestClient(create_app(llm=llm)) as c:
        assert c.post("/api/chat", json={"message": "hi"}, headers={}).status_code == 401
        c.post("/api/chat", json={"message": "alice task", "thread_id": "shared"}, headers=alice)
        assert c.get("/api/threads/shared", headers=bob).status_code == 404
        assert c.get("/api/threads", headers=bob).json() == []
        # Same thread id, different user -> a brand-new, separate conversation.
        c.post("/api/chat", json={"message": "bob task", "thread_id": "shared"}, headers=bob)
        bob_items = c.get("/api/threads/shared", headers=bob).json()["items"]
        assert [i.get("text") for i in bob_items] == ["bob task", "hi bob"]


def test_allowed_users_enforced(monkeypatch):
    from app import auth

    monkeypatch.setenv("TRUST_IAP", "true")
    monkeypatch.setenv("IAP_AUDIENCE", "aud")
    monkeypatch.setenv("ALLOWED_USERS", "alice@example.com")
    get_settings.cache_clear()
    monkeypatch.setattr(auth, "_verify_iap", lambda assertion, audience: assertion)
    with TestClient(create_app(llm=ScriptedChatModel(responses=[]))) as c:
        r = c.get("/api/threads", headers={"x-goog-iap-jwt-assertion": "mallory@example.com"})
    assert r.status_code == 403


def test_cli_chat_loop_with_rejection():
    llm = ScriptedChatModel(responses=[
        tool_call("run_command", {"command": "pytest"}),
        AIMessage(content="Okay, skipping tests."),
    ])
    inputs = iter(["run the tests", "not now", "exit"])
    output: list[str] = []

    async def run():
        async with agent_runtime(get_settings(), llm) as rt:
            from app.cli import chat_loop

            await chat_loop(rt, "dev", "cli-1", read=lambda _prompt: next(inputs), write=output.append)

    asyncio.run(run())
    text = "\n".join(output)
    assert "Approval needed: run_command" in text
    assert "rejected this action (not now)" in text
    assert "agent> Okay, skipping tests." in text
