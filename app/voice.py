"""Voice I/O: speech-to-text (Groq Whisper, or the browser's own recognizer) and text-to-speech
(the browser's speechSynthesis, or Google Cloud Text-to-Speech)."""
import re

from app.config import Settings

MAX_AUDIO_BYTES = 15 * 1024 * 1024  # ~15 min of opus; Groq's limit is 25 MB
MAX_SPEECH_CHARS = 1500

# Biases Whisper towards the words engineers actually say to this agent.
VOCABULARY = ("GitHub, pull request, PR, CI, pytest, ruff, mypy, npm, Terraform, dbt, BigQuery, "
              "Cloud Run, Cloud Logging, GCS bucket, Kubernetes, Docker, PySpark, SQL, JSON, YAML, API")

# Whisper still mishears some jargon; fix the common ones after transcription.
_TERM_FIXES = [
    (r"\bpy ?(?:test|dest|tests|taste)\b", "pytest"),
    (r"\bbig ?query\b", "BigQuery"),
    (r"\bgit ?hub\b", "GitHub"),
    (r"\bterra ?form\b", "Terraform"),
    (r"\bcloud run\b", "Cloud Run"),
    (r"\bpy ?spark\b", "PySpark"),
    (r"\bmy ?pie\b", "mypy"),
    (r"\bruff\b|\brough check\b", lambda m: "ruff check" if "check" in m.group(0).lower() else "ruff"),
    (r"\bd ?b ?t\b", "dbt"),
    (r"\bk8s\b|\bkubernetes\b", "Kubernetes"),
]


def normalize_terms(text: str) -> str:
    for pattern, replacement in _TERM_FIXES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


VOICE_ADDENDUM = """
VOICE MODE: the user is speaking to you and your final answer will be read aloud.
Begin the final answer with 1-3 short plain-language sentences meant to be heard: no Markdown,
no code, no URLs, no file paths unless essential. If you have more detail (code, diffs, tables),
put a line containing only --- after the spoken part and write the details below it for the screen."""


def stt_provider(settings: Settings) -> str:
    if settings.voice_stt_provider != "auto":
        return settings.voice_stt_provider
    return "groq" if settings.groq_api_key else "browser"


async def transcribe(audio: bytes, content_type: str, settings: Settings, hint: str = "") -> str:
    if stt_provider(settings) != "groq":
        raise ValueError("Server-side transcription is disabled; the browser recognizer is used instead.")
    from groq import AsyncGroq

    ext = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4", "audio/mpeg": "mp3",
           "audio/wav": "wav", "audio/x-wav": "wav"}.get(content_type.split(";")[0].strip(), "webm")
    client = AsyncGroq(api_key=settings.groq_api_key)
    result = await client.audio.transcriptions.create(
        model=settings.voice_stt_model,
        file=(f"speech.{ext}", audio),
        prompt=f"{VOCABULARY}. {hint}"[:800],
        language=settings.voice_language.split("-")[0] or None,
        response_format="json",
        temperature=0,
    )
    return normalize_terms(result.text.strip())


def spoken_part(text: str) -> str:
    """What to read aloud: the part before '---', without code blocks or Markdown noise."""
    text = re.split(r"^\s*---\s*$", text, maxsplit=1, flags=re.MULTILINE)[0]
    text = re.sub(r"```.*?(```|$)", " (code shown on screen) ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "a link on screen", text)
    text = re.sub(r"^\s*(#{1,6}|[-*]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_#>|]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_SPEECH_CHARS:
        text = text[:MAX_SPEECH_CHARS].rsplit(". ", 1)[0] + ". The rest is on screen."
    return text


async def synthesize(text: str, settings: Settings) -> bytes:
    """Google Cloud Text-to-Speech -> MP3 bytes (uses the Cloud Run service account / ADC)."""
    if settings.voice_tts_provider != "google":
        raise ValueError("Server-side speech is disabled; the browser voice is used instead.")
    from google.cloud import texttospeech_v1 as tts

    client = tts.TextToSpeechAsyncClient()
    response = await client.synthesize_speech(
        input=tts.SynthesisInput(text=text),
        voice=tts.VoiceSelectionParams(language_code=settings.voice_language, name=settings.voice_tts_voice or None),
        audio_config=tts.AudioConfig(audio_encoding=tts.AudioEncoding.MP3, speaking_rate=1.05),
    )
    return response.audio_content
