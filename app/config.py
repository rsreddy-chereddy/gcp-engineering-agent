"""Runtime configuration, read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=False)

DEFAULT_ALLOWED_COMMANDS = (
    "pytest,python -m pytest,ruff check,ruff format --check,mypy,"
    "npm ci,npm test,npm run lint,npm run build,"
    "terraform init -backend=false,terraform fmt -check,terraform validate,"
    "dbt deps,dbt compile,dbt test,make test,make lint"
)


def _list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_model: str
    llm_temperature: float
    max_agent_steps: int
    context_keep_recent: int

    # Web access control
    app_api_token: str
    trust_iap: bool
    iap_audience: str
    allowed_users: list[str]
    allow_unauthenticated_local: bool
    rate_limit_per_minute: int

    # GitHub
    github_token: str
    github_allowed_repos: list[str]
    github_api_url: str
    github_clone_base: str
    git_author_name: str
    git_author_email: str

    # Local workspace / command execution
    workspace_root: Path
    allowed_commands: list[str]
    commands_require_approval: bool
    command_timeout_seconds: int
    workspace_ttl_hours: int

    # GCP
    gcp_project: str
    bq_location: str
    bq_max_bytes_billed: int
    gcs_allowed_buckets: list[str]

    # Persistence and extra tools
    database_url: str
    mcp_servers_json: str
    mcp_readonly_tools: list[str]

    # Voice
    groq_api_key: str
    voice_stt_provider: str  # auto | groq | browser
    voice_stt_model: str
    voice_tts_provider: str  # browser | google
    voice_tts_voice: str
    voice_language: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_model=os.getenv("LLM_MODEL", "groq:openai/gpt-oss-120b"),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
            max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "60")),
            context_keep_recent=int(os.getenv("CONTEXT_KEEP_RECENT", "24")),
            app_api_token=os.getenv("APP_API_TOKEN", "").strip(),
            trust_iap=_bool("TRUST_IAP"),
            iap_audience=os.getenv("IAP_AUDIENCE", "").strip(),
            allowed_users=[u.lower() for u in _list("ALLOWED_USERS")],
            allow_unauthenticated_local=_bool("ALLOW_UNAUTHENTICATED_LOCAL"),
            rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "20")),
            github_token=os.getenv("GITHUB_TOKEN", "").strip(),
            github_allowed_repos=[r.lower() for r in _list("GITHUB_ALLOWED_REPOS")],
            github_api_url=os.getenv("GITHUB_API_URL", "https://api.github.com").rstrip("/"),
            github_clone_base=os.getenv("GITHUB_CLONE_BASE", "https://github.com").rstrip("/"),
            git_author_name=os.getenv("GIT_AUTHOR_NAME", "Engineering Agent"),
            git_author_email=os.getenv(
                "GIT_AUTHOR_EMAIL", "engineering-agent@users.noreply.github.com"
            ),
            workspace_root=Path(os.getenv("WORKSPACE_ROOT", "/tmp/agent-workspaces")).resolve(),
            allowed_commands=_list("ALLOWED_COMMANDS", DEFAULT_ALLOWED_COMMANDS),
            commands_require_approval=_bool("COMMANDS_REQUIRE_APPROVAL", True),
            command_timeout_seconds=int(os.getenv("COMMAND_TIMEOUT_SECONDS", "300")),
            workspace_ttl_hours=int(os.getenv("WORKSPACE_TTL_HOURS", "48")),
            gcp_project=os.getenv("GOOGLE_CLOUD_PROJECT", "").strip(),
            bq_location=os.getenv("BQ_LOCATION", "US").strip(),
            bq_max_bytes_billed=int(os.getenv("BQ_MAX_BYTES_BILLED", str(1_000_000_000))),
            gcs_allowed_buckets=_list("GCS_ALLOWED_BUCKETS"),
            database_url=os.getenv("DATABASE_URL", "").strip(),
            mcp_servers_json=os.getenv("MCP_SERVERS_JSON", "").strip(),
            mcp_readonly_tools=_list("MCP_READONLY_TOOLS"),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            voice_stt_provider=os.getenv("VOICE_STT_PROVIDER", "auto").strip().lower(),
            voice_stt_model=os.getenv("VOICE_STT_MODEL", "whisper-large-v3-turbo"),
            voice_tts_provider=os.getenv("VOICE_TTS_PROVIDER", "browser").strip().lower(),
            voice_tts_voice=os.getenv("VOICE_TTS_VOICE", "en-US-Neural2-F"),
            voice_language=os.getenv("VOICE_LANGUAGE", "en-US"),
        )


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
