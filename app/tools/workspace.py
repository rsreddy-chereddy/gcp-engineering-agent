"""Per-conversation git workspace: clone, read, search, edit, diff and run allow-listed commands."""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.config import get_settings
from app.security import parse_allowed_command, redact, safe_join, scrubbed_env

MAX_READ_BYTES = 200_000
MAX_OUTPUT_CHARS = 12_000


def workspace_dir(config: RunnableConfig) -> Path:
    thread = config.get("configurable", {}).get("thread_id", "default")
    path = get_settings().workspace_root / thread
    path.mkdir(parents=True, exist_ok=True)
    os.utime(path)  # keeps active workspaces from being cleaned up
    return path


def venv_dir(config: RunnableConfig) -> Path:
    # Lives next to (not inside) the checkout, so it is never committed.
    return workspace_dir(config) / "venv"


def command_env(config: RunnableConfig) -> dict[str, str]:
    """Scrubbed env; if setup_python_env created a venv, its bin/ comes first on PATH."""
    env = scrubbed_env()
    venv = venv_dir(config)
    if (venv / "bin").is_dir():
        env["PATH"] = f"{venv / 'bin'}{os.pathsep}{env.get('PATH', '')}"
        env["VIRTUAL_ENV"] = str(venv)
    return env


def cleanup_workspaces(root: Path, ttl_hours: int) -> int:
    """Delete conversation workspaces untouched for ttl_hours. Returns how many were removed."""
    if not root.is_dir():
        return 0
    cutoff = time.time() - ttl_hours * 3600
    removed = 0
    for child in root.iterdir():
        if child.is_dir() and child.stat().st_mtime < cutoff:
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    return removed


def repo_dir(config: RunnableConfig) -> Path:
    path = workspace_dir(config) / "repo"
    if not (path / ".git").is_dir():
        raise ValueError("No repository cloned yet. Call clone_repository first.")
    return path


def load_meta(config: RunnableConfig) -> dict:
    meta = workspace_dir(config) / "meta.json"
    return json.loads(meta.read_text()) if meta.exists() else {}


def git(args: list[str], cwd: Path, *, auth: bool = False, timeout: int = 180) -> subprocess.CompletedProcess:
    """Run git without a shell. The token goes in a per-command header, never in the remote URL."""
    cmd = ["git"]
    token = get_settings().github_token
    if auth and token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        cmd += ["-c", f"http.extraHeader=Authorization: Basic {basic}"]
    result = subprocess.run(
        cmd + args, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=scrubbed_env()
    )
    if result.returncode != 0:
        raise RuntimeError(redact(f"git {args[0]} failed: {result.stderr.strip()[:2000]}"))
    return result


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


@tool
def clone_repository(repo: str, config: RunnableConfig, branch: str = "") -> str:
    """Clone an allow-listed GitHub repository ('owner/name') into this conversation's workspace.

    Re-cloning replaces any previous checkout. `branch` defaults to the repo's default branch.
    """
    settings = get_settings()
    repo = repo.strip().lower().removesuffix(".git")
    if repo not in settings.github_allowed_repos:
        return f"Repository '{repo}' is not allow-listed. Allowed: {settings.github_allowed_repos}"
    ws = workspace_dir(config)
    target = ws / "repo"
    for stale in (target, ws / "venv"):
        shutil.rmtree(stale, ignore_errors=True)
    args = ["clone", "--depth", "50"]
    if branch:
        args += ["--branch", branch]
    git([*args, f"{settings.github_clone_base}/{repo}.git", str(target)], ws, auth=True)
    base = git(["rev-parse", "--abbrev-ref", "HEAD"], target).stdout.strip()
    (ws / "meta.json").write_text(json.dumps({"repo": repo, "base_branch": base}))
    files = git(["ls-files"], target).stdout.splitlines()
    return f"Cloned {repo} (branch {base}, {len(files)} tracked files)."


@tool
def list_files(config: RunnableConfig, path: str = ".", recursive: bool = False) -> str:
    """List files in the cloned repository. Use recursive=True for a tracked-file tree (max 500)."""
    root = repo_dir(config)
    target = safe_join(root, path)
    if recursive:
        rel = str(target.relative_to(root)) if target != root else "."
        files = git(["ls-files", "--", rel], root).stdout.splitlines()
        return _truncate("\n".join(files[:500]) + (f"\n... {len(files) - 500} more" if len(files) > 500 else ""))
    if not target.is_dir():
        return f"Not a directory: {path}"
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir() if p.name != ".git")
    return "\n".join(entries[:300]) or "(empty directory)"


@tool
def read_file(path: str, config: RunnableConfig, start_line: int = 1, end_line: int = 0) -> str:
    """Read a text file from the repository with line numbers. end_line=0 means to the end."""
    target = safe_join(repo_dir(config), path)
    if not target.is_file():
        return f"File not found: {path}"
    if target.stat().st_size > MAX_READ_BYTES:
        return f"File too large ({target.stat().st_size} bytes). Read a line range instead."
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return "File is not UTF-8 text."
    start = max(start_line, 1)
    end = end_line if end_line > 0 else len(lines)
    body = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(lines[start - 1 : end], start))
    return _truncate(body) or "(empty file)"


@tool
def search_code(pattern: str, config: RunnableConfig, path: str = ".") -> str:
    """Search tracked files with an extended regex (git grep). Returns file:line:match, max 200 hits."""
    root = repo_dir(config)
    rel = str(safe_join(root, path).relative_to(root)) if path not in ("", ".") else "."
    result = subprocess.run(
        ["git", "grep", "-n", "-I", "-E", "-e", pattern, "--", rel],
        cwd=root, capture_output=True, text=True, timeout=60, env=scrubbed_env(),
    )
    if result.returncode == 1:
        return "No matches."
    if result.returncode != 0:
        return f"Search failed: {result.stderr.strip()[:500]}"
    hits = result.stdout.splitlines()
    return _truncate("\n".join(hits[:200]) + (f"\n... {len(hits) - 200} more" if len(hits) > 200 else ""))


@tool
def write_file(path: str, content: str, config: RunnableConfig) -> str:
    """Create or overwrite a file in the workspace checkout (local only; nothing is pushed)."""
    target = safe_join(repo_dir(config), path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {path} ({len(content)} chars)."


@tool
def replace_in_file(path: str, old_text: str, new_text: str, config: RunnableConfig) -> str:
    """Replace one exact, unique occurrence of old_text with new_text in a repository file."""
    target = safe_join(repo_dir(config), path)
    if not target.is_file():
        return f"File not found: {path}"
    text = target.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count != 1:
        return f"old_text must match exactly once; found {count} matches. Re-read the file and retry."
    target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
    return f"Updated {path}."


def workspace_diff(config: RunnableConfig, limit: int = MAX_OUTPUT_CHARS) -> str:
    root = repo_dir(config)
    git(["add", "-A", "--intent-to-add"], root)
    status = git(["status", "--short"], root).stdout
    diff = git(["diff"], root).stdout
    return _truncate(f"{status}\n{diff}".strip(), limit) or "No changes."


@tool
def git_diff(config: RunnableConfig) -> str:
    """Show `git status` and the full diff of uncommitted changes in the workspace."""
    return workspace_diff(config)


@tool
def run_command(command: str, config: RunnableConfig) -> str:
    """Run an allow-listed command (tests, linters, terraform validate...) in the repository.

    Runs without a shell and without any of the agent's credentials in the environment.
    """
    settings = get_settings()
    root = repo_dir(config)
    argv = parse_allowed_command(command, settings.allowed_commands)
    try:
        result = subprocess.run(
            argv, cwd=root, capture_output=True, text=True,
            timeout=settings.command_timeout_seconds, env=command_env(config),
        )
    except FileNotFoundError:
        return f"Executable not found: {argv[0]}"
    except subprocess.TimeoutExpired:
        return f"Command timed out after {settings.command_timeout_seconds}s."
    output = (result.stdout + "\n" + result.stderr).strip()
    return f"Exit code: {result.returncode}\n{_truncate(output)}"


_PACKAGE_SPEC = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-\[\],<>=!~]*$")


@tool
def setup_python_env(config: RunnableConfig, extra_packages: list[str] | None = None) -> str:
    """Create an isolated virtualenv for the cloned repo and install its dependencies.

    Installs every requirements*.txt, or the project itself (pyproject.toml) with dev/test extras,
    plus optional `extra_packages` (plain names/version pins, e.g. ["pytest", "ruff==0.6.9"]).
    Afterwards run_command uses this venv, so `pytest` / `python -m pytest` see the deps.
    """
    root = repo_dir(config)
    venv = venv_dir(config)
    extras = extra_packages or []
    bad = [p for p in extras if not _PACKAGE_SPEC.match(p)]
    if bad:
        return f"Rejected package specs (names and version pins only): {bad}"
    if not (venv / "bin" / "python").exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, capture_output=True, timeout=120)

    targets: list[str] = []
    requirements = sorted(root.glob("requirements*.txt"))
    for req in requirements:
        targets += ["-r", str(req)]
    if not requirements and (root / "pyproject.toml").exists():
        targets += ["-e", ".[dev,test]"]
    targets += extras
    if not targets:
        return f"Created virtualenv at {venv.name}/; found no requirements*.txt or pyproject.toml to install."

    pip = [str(venv / "bin" / "python"), "-m", "pip", "install", "--disable-pip-version-check", "-q"]
    try:
        result = subprocess.run(pip + targets, cwd=root, capture_output=True, text=True,
                                timeout=900, env=command_env(config), check=False)
    except subprocess.TimeoutExpired:
        return "pip install timed out after 900s."
    output = (result.stdout + "\n" + result.stderr).strip()
    installed = ", ".join(t for t in targets if t not in ("-r", "-e"))
    return f"pip install {installed} -> exit code {result.returncode}\n{_truncate(output, 4000)}"


WORKSPACE_TOOLS = [
    clone_repository, list_files, read_file, search_code,
    write_file, replace_in_file, git_diff, setup_python_env, run_command,
]
