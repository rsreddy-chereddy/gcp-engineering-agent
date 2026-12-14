"""End-to-end API tests with a scripted LLM: chat, tool use, approval and rejection, auth."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.main import create_app
from tests.conftest import TEST_TOKEN, ScriptedChatModel, tool_call

AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}


def client_with(*responses) -> TestClient:
    return TestClient(create_app(llm=ScriptedChatModel(responses=list(responses))))


def test_health_and_auth():
    with client_with() as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.post("/api/chat", json={"message": "hi"}).status_code == 401
        assert c.post("/api/chat", json={"message": "hi"}, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_plain_chat():
    with client_with(AIMessage(content="Hello! What should we build?")) as c:
        r = c.post("/api/chat", json={"message": "hi"}, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == "Hello! What should we build?" and body["pending_approval"] is None


def test_read_only_tool_runs_without_approval(remote_repo):
    with client_with(
        tool_call("clone_repository", {"repo": "acme/widgets"}),
        AIMessage(content="Cloned it."),
    ) as c:
        body = c.post("/api/chat", json={"message": "clone acme/widgets"}, headers=AUTH).json()
    assert body["tool_activity"][0]["tool"] == "clone_repository"
    assert "Cloned acme/widgets" in body["tool_activity"][0]["preview"]
    assert body["reply"] == "Cloned it."


def test_approval_flow_approve(remote_repo):
    with client_with(
        tool_call("clone_repository", {"repo": "acme/widgets"}),
        tool_call("run_command", {"command": "npm test"}, call_id="call_2"),
        AIMessage(content="Ran the tests."),
    ) as c:
        first = c.post("/api/chat", json={"message": "run tests", "thread_id": "t1"}, headers=AUTH).json()
        pending = first["pending_approval"]
        assert pending["tool_calls"][0]["name"] == "run_command"

        # New messages are refused while an approval is pending.
        assert c.post("/api/chat", json={"message": "hey", "thread_id": "t1"}, headers=AUTH).status_code == 409

        second = c.post("/api/approve", json={"thread_id": "t1", "approved": True}, headers=AUTH).json()
    assert second["tool_activity"][0]["tool"] == "run_command"
    assert second["reply"] == "Ran the tests." and second["pending_approval"] is None


def test_approval_flow_reject():
    llm = ScriptedChatModel(responses=[
        tool_call("github_create_pull_request", {"title": "x", "body": "y", "branch_name": "z"}),
        AIMessage(content="Okay, I won't open the PR."),
    ])
    with TestClient(create_app(llm=llm)) as c:
        first = c.post("/api/chat", json={"message": "open a PR", "thread_id": "t2"}, headers=AUTH).json()
        assert first["pending_approval"]["tool_calls"][0]["name"] == "github_create_pull_request"
        second = c.post(
            "/api/approve", json={"thread_id": "t2", "approved": False, "reason": "not yet"}, headers=AUTH
        ).json()
    assert second["reply"] == "Okay, I won't open the PR."
    assert second["tool_activity"][0]["status"] == "error"
    last_prompt = llm.seen[-1]
    assert "rejected this action (not yet)" in last_prompt[-1].content


def test_approve_without_pending_is_conflict():
    with client_with(AIMessage(content="hi")) as c:
        c.post("/api/chat", json={"message": "hi", "thread_id": "t3"}, headers=AUTH)
        assert c.post("/api/approve", json={"thread_id": "t3", "approved": True}, headers=AUTH).status_code == 409


@pytest.mark.parametrize("thread_id", ["../etc", "a b", "x" * 65])
def test_thread_id_validation(thread_id):
    with client_with() as c:
        assert c.post("/api/chat", json={"message": "hi", "thread_id": thread_id}, headers=AUTH).status_code == 422
