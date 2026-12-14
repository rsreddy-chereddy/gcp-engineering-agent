"""Voice: transcription/speech endpoints, speakable-text extraction and the voice-mode prompt."""
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import main as app_main
from app.config import get_settings
from app.main import create_app
from app.voice import VOICE_ADDENDUM, spoken_part, stt_provider
from tests.conftest import TEST_TOKEN, ScriptedChatModel

AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}


def _settings(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    return get_settings()


def test_spoken_part_strips_details_code_and_markdown():
    reply = "I fixed **add()** in `calc.py`; see [PR](https://x.y/1).\n---\n```diff\n+ a + b\n```"
    assert spoken_part(reply) == "I fixed add() in calc.py; see PR."
    assert spoken_part("Run this:\n```bash\nmake test\n```\nThen tell me.") == \
        "Run this: (code shown on screen) Then tell me."
    long = "This is a sentence. " * 200
    assert spoken_part(long).endswith("The rest is on screen.") and len(spoken_part(long)) < 1600


def test_stt_provider_auto_detects_groq(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert stt_provider(_settings(monkeypatch)) == "browser"
    assert stt_provider(_settings(monkeypatch, GROQ_API_KEY="gsk_test")) == "groq"
    assert stt_provider(_settings(monkeypatch, VOICE_STT_PROVIDER="browser")) == "browser"


def test_transcribe_endpoint(monkeypatch):
    _settings(monkeypatch, GROQ_API_KEY="gsk_test")
    seen = {}

    async def fake_transcribe(audio, content_type, settings, hint=""):
        seen.update(audio=audio, content_type=content_type, hint=hint)
        return "clone acme widgets and run the tests"

    monkeypatch.setattr(app_main, "transcribe", fake_transcribe)
    with TestClient(create_app(llm=ScriptedChatModel(responses=[]))) as c:
        r = c.post("/api/voice/transcribe", content=b"\x1aE\xdf\xa3fake-webm",
                   headers={**AUTH, "Content-Type": "audio/webm;codecs=opus"})
        assert r.json() == {"text": "clone acme widgets and run the tests"}
        assert seen["content_type"].startswith("audio/webm") and "acme/widgets" in seen["hint"]

        empty = c.post("/api/voice/transcribe", content=b"", headers={**AUTH, "Content-Type": "audio/webm"})
        assert empty.status_code == 400
        too_big = b"0" * (15 * 1024 * 1024 + 1)
        assert c.post("/api/voice/transcribe", content=too_big,
                      headers={**AUTH, "Content-Type": "audio/webm"}).status_code == 413
        assert c.post("/api/voice/transcribe", content=b"x", headers={"Content-Type": "audio/webm"}).status_code == 401


def test_transcribe_disabled_without_groq(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    _settings(monkeypatch)
    with TestClient(create_app(llm=ScriptedChatModel(responses=[]))) as c:
        r = c.post("/api/voice/transcribe", content=b"x", headers={**AUTH, "Content-Type": "audio/webm"})
        assert r.status_code == 404
        assert c.get("/api/config", headers=AUTH).json()["voice"] == {"stt": "browser", "tts": "browser",
                                                                     "language": "en-US"}


def test_speak_endpoint_uses_google_tts(monkeypatch):
    _settings(monkeypatch, VOICE_TTS_PROVIDER="google")
    spoken = []

    async def fake_synthesize(text, settings):
        spoken.append(text)
        return b"ID3fake-mp3"

    monkeypatch.setattr(app_main, "synthesize", fake_synthesize)
    with TestClient(create_app(llm=ScriptedChatModel(responses=[]))) as c:
        r = c.post("/api/voice/speak", json={"text": "All **green**.\n---\n```\nlogs\n```"}, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg" and r.content == b"ID3fake-mp3"
    assert spoken == ["All green."]  # only the speakable part is sent to TTS


def test_speak_disabled_for_browser_tts():
    with TestClient(create_app(llm=ScriptedChatModel(responses=[]))) as c:
        assert c.post("/api/voice/speak", json={"text": "hi"}, headers=AUTH).status_code == 404


def test_voice_flag_switches_prompt_per_turn():
    llm = ScriptedChatModel(responses=[AIMessage(content="Sure."), AIMessage(content="Typed answer.")])
    with TestClient(create_app(llm=llm)) as c:
        c.post("/api/chat", json={"message": "what failed?", "thread_id": "v1", "voice": True}, headers=AUTH)
        assert VOICE_ADDENDUM in llm.seen[-1][0].content
        c.post("/api/chat", json={"message": "now typed", "thread_id": "v1"}, headers=AUTH)
        assert VOICE_ADDENDUM not in llm.seen[-1][0].content


def test_normalize_terms_fixes_common_mishearings():
    from app.voice import normalize_terms

    heard = "clone my repository, run pydest, and open a pull request if big query tests pass on git hub"
    assert normalize_terms(heard) == (
        "clone my repository, run pytest, and open a pull request if BigQuery tests pass on GitHub")
    assert normalize_terms("run rough check then my pie, then terra form validate") == \
        "run ruff check then mypy, then Terraform validate"
    assert normalize_terms("the pie chart is ready") == "the pie chart is ready"  # no false positive
