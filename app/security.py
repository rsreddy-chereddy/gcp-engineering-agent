"""Security guards shared by tools and the API: paths, SQL, commands, secrets."""
import os
import re
import shlex
from pathlib import Path

# --------------------------------------------------------------------------- paths


def safe_join(root: Path, relative_path: str) -> Path:
    """Resolve a user/LLM-supplied path, refusing anything outside `root` or inside .git."""
    root = root.resolve()
    candidate = (root / (relative_path or ".")).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Path '{relative_path}' is outside the workspace.")
    if ".git" in candidate.relative_to(root).parts:
        raise ValueError("Access to .git internals is not allowed.")
    return candidate


# --------------------------------------------------------------------------- SQL

_READ_ONLY_SQL = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|CREATE|DROP|ALTER|TRUNCATE|CALL|EXPORT|LOAD|GRANT|"
    r"REVOKE|EXECUTE|DECLARE|BEGIN|COMMIT|ROLLBACK|SET)\b",
    re.IGNORECASE,
)
_SQL_STRINGS_AND_COMMENTS = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|--[^\n]*|/\*.*?\*/", re.DOTALL)


def validate_read_only_sql(query: str) -> bool:
    """Defense in depth: allow a single SELECT/WITH statement only.

    IAM (dataViewer, no write roles) is the real control; this just stops obvious misuse.
    """
    cleaned = (query or "").strip()
    if not cleaned or len(cleaned) > 20_000 or not _READ_ONLY_SQL.match(cleaned):
        return False
    body = _SQL_STRINGS_AND_COMMENTS.sub("''", cleaned).strip()
    body = body.removesuffix(";")
    return ";" not in body and not _FORBIDDEN_SQL.search(body)


# --------------------------------------------------------------------------- commands


def parse_allowed_command(command: str, allowed: list[str]) -> list[str]:
    """Split a command (no shell) and require it to start with an allow-listed prefix."""
    argv = shlex.split(command)
    if not argv:
        raise ValueError("Empty command.")
    for prefix in allowed:
        p = shlex.split(prefix)
        if argv[: len(p)] == p:
            return argv
    raise ValueError(f"Command not allowed. Allowed prefixes: {', '.join(allowed)}")


def scrubbed_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Minimal environment for subprocesses: no API keys or tokens leak to repo code."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TERM")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update({"GIT_TERMINAL_PROMPT": "0", "PYTHONDONTWRITEBYTECODE": "1"})
    env.update(extra or {})
    return env


# --------------------------------------------------------------------------- secrets

_SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
]
_SECRET_ENV_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|DATABASE_URL)$", re.IGNORECASE)


def _secret_env_values() -> list[str]:
    return [v for k, v in os.environ.items() if _SECRET_ENV_NAME.search(k) and len(v) >= 8]


def redact(text: str) -> str:
    """Remove configured secret values and well-known credential formats from text."""
    if not isinstance(text, str) or not text:
        return text
    for value in _secret_env_values():
        text = text.replace(value, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text
