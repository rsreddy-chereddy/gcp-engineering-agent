from pathlib import Path

import pytest

from app.security import parse_allowed_command, redact, safe_join, scrubbed_env, validate_read_only_sql


def test_safe_join_blocks_traversal_and_git(tmp_path: Path):
    assert safe_join(tmp_path, "a/b.py") == tmp_path / "a" / "b.py"
    for bad in ("../x", "/etc/passwd", "a/../../x", ".git/config"):
        with pytest.raises(ValueError):
            safe_join(tmp_path, bad)


def test_safe_join_blocks_symlink_escape(tmp_path: Path):
    (tmp_path / "link").symlink_to("/etc")
    with pytest.raises(ValueError):
        safe_join(tmp_path, "link/passwd")


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "with t as (select 1 x) select x from t;",
    "SELECT 'drop table x; delete' AS s",
    "SELECT * FROM `p.d.t` -- update later",
])
def test_sql_allowed(sql):
    assert validate_read_only_sql(sql)


@pytest.mark.parametrize("sql", [
    "", "DELETE FROM t", "SELECT 1; DROP TABLE t", "CREATE TABLE t AS SELECT 1",
    "SELECT 1; SELECT 2", "EXPORT DATA OPTIONS() AS SELECT 1", "INSERT INTO t SELECT 1",
])
def test_sql_rejected(sql):
    assert not validate_read_only_sql(sql)


def test_command_allowlist():
    allowed = ["pytest", "python -m pytest", "npm test"]
    assert parse_allowed_command("pytest -q tests/", allowed) == ["pytest", "-q", "tests/"]
    assert parse_allowed_command("python -m pytest -x", allowed)[:3] == ["python", "-m", "pytest"]
    for bad in ("python -c 'import os'", "rm -rf /", "npm install evil", "bash -c pytest", ""):
        with pytest.raises(ValueError):
            parse_allowed_command(bad, allowed)


def test_scrubbed_env_drops_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secretsecretsecret")
    env = scrubbed_env()
    assert "GROQ_API_KEY" not in env and "PATH" in env


def test_redact(monkeypatch):
    monkeypatch.setenv("MY_SERVICE_TOKEN", "super-secret-value-123")
    text = "token super-secret-value-123 and ghp_abcdefghijklmnopqrstuvwxyz0123 and sk-ant-abcdefghijklmnopqrstuv"
    out = redact(text)
    assert "super-secret" not in out and "ghp_" not in out and "sk-ant" not in out
    assert out.count("[REDACTED]") == 3
