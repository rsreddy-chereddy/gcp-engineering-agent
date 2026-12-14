import subprocess
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.config import get_settings

TEST_TOKEN = "test-token-0123456789"


class ScriptedChatModel(BaseChatModel):
    """Fake LLM that returns pre-scripted AIMessages (with tool calls) in order."""

    responses: list[AIMessage]
    seen: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted"


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args}])


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    for key in ("TRUST_IAP", "DATABASE_URL", "MCP_SERVERS_JSON", "ALLOWED_USERS", "GITHUB_TOKEN",
                "VOICE_STT_PROVIDER", "VOICE_TTS_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("APP_API_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("GITHUB_ALLOWED_REPOS", "acme/widgets")
    monkeypatch.setenv("GITHUB_CLONE_BASE", str(tmp_path / "remotes"))
    monkeypatch.setenv("GITHUB_API_URL", "https://api.github.test")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-project")
    monkeypatch.setenv("GCS_ALLOWED_BUCKETS", "allowed-bucket")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    get_settings.cache_clear()
    from app import auth
    auth._calls.clear()
    yield
    get_settings.cache_clear()


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def remote_repo(tmp_path) -> Path:
    """A bare 'GitHub' remote at <GITHUB_CLONE_BASE>/acme/widgets.git with a tiny Python project."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (src / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    _git("init", "-b", "main", cwd=src)
    _git("add", ".", cwd=src)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init", cwd=src)
    bare = tmp_path / "remotes" / "acme" / "widgets.git"
    bare.parent.mkdir(parents=True)
    _git("clone", "--bare", str(src), str(bare), cwd=tmp_path)
    return bare


CONFIG = {"configurable": {"thread_id": "thread-a"}}


def parse_sse(text: str) -> list[tuple[str, dict]]:
    import json

    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events
