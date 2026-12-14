"""Conversations and memories survive a restart with Postgres. Run with TEST_DATABASE_URL=postgresql://..."""
import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import get_settings
from app.main import create_app
from tests.conftest import TEST_TOKEN, ScriptedChatModel, tool_call

DB = os.getenv("TEST_DATABASE_URL")
AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.mark.skipif(not DB, reason="TEST_DATABASE_URL not set")
def test_threads_and_memories_survive_restart(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB)
    get_settings.cache_clear()
    first = ScriptedChatModel(responses=[
        tool_call("save_memory", {"content": "deploys go through Cloud Build"}),
        AIMessage(content="Remembered."),
    ])
    with TestClient(create_app(llm=first)) as c:
        c.post("/api/chat", json={"message": "persist me", "thread_id": "pg1"}, headers=AUTH)

    # "Restart": a brand-new app and runtime against the same database.
    second = ScriptedChatModel(responses=[AIMessage(content="Still here.")])
    with TestClient(create_app(llm=second)) as c:
        assert "pg1" in [t["thread_id"] for t in c.get("/api/threads", headers=AUTH).json()]
        texts = [i.get("text") for i in c.get("/api/threads/pg1", headers=AUTH).json()["items"]]
        assert texts[0] == "persist me" and texts[-1] == "Remembered."
        memories = c.get("/api/memories", headers=AUTH).json()
        assert any(m["content"] == "deploys go through Cloud Build" for m in memories)

        c.post("/api/chat", json={"message": "again", "thread_id": "pg1"}, headers=AUTH)
        assert "deploys go through Cloud Build" in second.seen[-1][0].content
        c.delete("/api/threads/pg1", headers=AUTH)
        for m in c.get("/api/memories", headers=AUTH).json():
            c.delete(f"/api/memories/{m['id']}", headers=AUTH)
