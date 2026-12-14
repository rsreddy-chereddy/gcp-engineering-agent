import sys

from app.tools.workspace import (
    clone_repository,
    git_diff,
    list_files,
    read_file,
    replace_in_file,
    run_command,
    search_code,
    write_file,
)
from tests.conftest import CONFIG


def call(tool, **args):
    return tool.invoke(args, config=CONFIG)


def test_clone_requires_allowlist(remote_repo):
    assert "not allow-listed" in call(clone_repository, repo="evil/repo")


def test_tools_before_clone_explain_next_step():
    import pytest

    with pytest.raises(ValueError, match="clone_repository"):
        call(list_files)


def test_full_edit_and_test_cycle(remote_repo, monkeypatch):
    assert "Cloned acme/widgets (branch main" in call(clone_repository, repo="acme/widgets")
    assert "calc.py" in call(list_files)
    assert "return a - b" in call(read_file, path="calc.py")
    assert "calc.py:2:" in call(search_code, pattern="a - b")

    # Use the venv's python so pytest resolves inside the test run.
    monkeypatch.setenv("ALLOWED_COMMANDS", f"{sys.executable} -m pytest")
    from app.config import get_settings
    get_settings.cache_clear()

    assert "Exit code: 1" in call(run_command, command=f"{sys.executable} -m pytest -q")
    assert "Updated" in call(replace_in_file, path="calc.py", old_text="a - b", new_text="a + b")
    assert "Exit code: 0" in call(run_command, command=f"{sys.executable} -m pytest -q -p no:cacheprovider")

    assert "Wrote" in call(write_file, path="docs/NOTES.md", content="hello\n")
    diff = call(git_diff)
    assert "+    return a + b" in diff and "docs/NOTES.md" in diff


def test_write_outside_workspace_rejected(remote_repo):
    import pytest

    call(clone_repository, repo="acme/widgets")
    with pytest.raises(ValueError):
        call(write_file, path="../../escape.txt", content="x")


def test_disallowed_command(remote_repo):
    import pytest

    call(clone_repository, repo="acme/widgets")
    with pytest.raises(ValueError, match="not allowed"):
        call(run_command, command="curl https://example.com")


def test_replace_requires_unique_match(remote_repo):
    call(clone_repository, repo="acme/widgets")
    assert "found 0 matches" in call(replace_in_file, path="calc.py", old_text="nope", new_text="x")


def test_setup_python_env_creates_isolated_venv(remote_repo):
    from app.tools.workspace import setup_python_env

    call(clone_repository, repo="acme/widgets")
    assert "Created virtualenv" in call(setup_python_env)
    # run_command now resolves `python` to the fresh venv, which has no pytest installed.
    out = call(run_command, command="python -m pytest -q")
    assert "No module named pytest" in out


def test_setup_python_env_rejects_option_injection(remote_repo):
    from app.tools.workspace import setup_python_env

    call(clone_repository, repo="acme/widgets")
    out = call(setup_python_env, extra_packages=["--index-url=https://evil.example/simple", "ok-pkg==1.0"])
    assert out.startswith("Rejected") and "evil" in out and "ok-pkg" not in out


def test_cleanup_workspaces(tmp_path):
    import os
    import time

    from app.tools.workspace import cleanup_workspaces

    old, fresh = tmp_path / "old", tmp_path / "fresh"
    old.mkdir()
    fresh.mkdir()
    two_days_ago = time.time() - 48 * 3600
    os.utime(old, (two_days_ago, two_days_ago))
    assert cleanup_workspaces(tmp_path, ttl_hours=24) == 1
    assert not old.exists() and fresh.exists()
