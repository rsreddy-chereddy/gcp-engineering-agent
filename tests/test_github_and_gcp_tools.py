import json
import subprocess

import httpx
import pytest

from app.tools import github
from app.tools.gcp import bigquery_query, gcs_list_objects
from app.tools.workspace import clone_repository, replace_in_file
from tests.conftest import CONFIG


@pytest.fixture
def fake_github(monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/repos/acme/widgets/issues":
            return httpx.Response(200, json=[
                {"number": 7, "state": "open", "title": "add() is wrong"},
                {"number": 8, "state": "open", "title": "a PR", "pull_request": {}},
            ])
        if request.method == "POST" and request.url.path == "/repos/acme/widgets/pulls":
            return httpx.Response(201, json={"html_url": "https://github.test/acme/widgets/pull/9"})
        return httpx.Response(404, json={})

    monkeypatch.setattr(github, "transport", httpx.MockTransport(handler))
    return requests


def test_list_issues_filters_prs(fake_github):
    out = github.github_list_issues.invoke({"repo": "acme/widgets"})
    assert "#7" in out and "#8" not in out


def test_github_rejects_unlisted_repo(fake_github):
    with pytest.raises(ValueError):
        github.github_list_issues.invoke({"repo": "someone/else"})


def test_create_pull_request_pushes_agent_branch(remote_repo, fake_github):
    clone_repository.invoke({"repo": "acme/widgets"}, config=CONFIG)
    replace_in_file.invoke({"path": "calc.py", "old_text": "a - b", "new_text": "a + b"}, config=CONFIG)

    out = github.github_create_pull_request.invoke(
        {"title": "Fix add()", "body": "Fixes #7", "branch_name": "Fix Add!"}, config=CONFIG
    )
    assert "pull/9" in out

    branches = subprocess.run(["git", "branch"], cwd=remote_repo, capture_output=True, text=True).stdout
    assert "agent/fix-add" in branches
    payload = json.loads(fake_github[-1].content)
    assert payload == {**payload, "head": "agent/fix-add", "base": "main", "draft": True}


def test_create_pull_request_with_no_changes(remote_repo, fake_github):
    clone_repository.invoke({"repo": "acme/widgets"}, config=CONFIG)
    out = github.github_create_pull_request.invoke(
        {"title": "x", "body": "", "branch_name": "x"}, config=CONFIG
    )
    assert "Nothing to commit" in out


def test_bigquery_rejects_writes_before_any_api_call():
    assert "Rejected" in bigquery_query.invoke({"sql": "DROP TABLE d.t"})


def test_gcs_requires_allowlisted_bucket():
    assert "not allow-listed" in gcs_list_objects.invoke({"bucket": "other-bucket"})


def _mock(monkeypatch, routes: dict):
    """routes: {(method, path): (status, json_or_text)}"""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status, payload = routes.get((request.method, request.url.path), (404, {}))
        if isinstance(payload, str):
            return httpx.Response(status, text=payload)
        return httpx.Response(status, json=payload)

    monkeypatch.setattr(github, "transport", httpx.MockTransport(handler))
    return seen


def test_ci_failures_include_log_tail(monkeypatch):
    log_text = "\n".join(f"line {i}" for i in range(300)) + "\nE   AssertionError: 5 != -1"
    _mock(monkeypatch, {
        ("GET", "/repos/acme/widgets/commits/agent/fix/check-runs"): (200, {"check_runs": [
            {"id": 55, "name": "tests", "status": "completed", "conclusion": "failure",
             "app": {"slug": "github-actions"}, "output": {"summary": "1 failed"}},
            {"id": 56, "name": "lint", "status": "completed", "conclusion": "success", "app": {"slug": "x"}},
        ]}),
        ("GET", "/repos/acme/widgets/actions/jobs/55/logs"): (200, log_text),
    })
    out = github.github_ci_failures.invoke({"repo": "acme/widgets", "ref": "agent/fix"})
    assert "=== tests: failure" in out and "AssertionError: 5 != -1" in out
    assert "line 100" not in out and "lint" not in out  # only the tail, only failures


def test_ci_failures_when_green(monkeypatch):
    _mock(monkeypatch, {("GET", "/repos/acme/widgets/commits/main/check-runs"): (200, {"check_runs": [
        {"id": 1, "name": "tests", "status": "completed", "conclusion": "success"}]})})
    assert "No failed checks on main. tests=success" in github.github_ci_failures.invoke(
        {"repo": "acme/widgets", "ref": "main"})


def test_get_pull_request_summarises_files_and_checks(monkeypatch):
    _mock(monkeypatch, {
        ("GET", "/repos/acme/widgets/pulls/3"): (200, {
            "number": 3, "title": "Fix add", "state": "open", "draft": True, "body": "Fixes #7",
            "mergeable": True, "head": {"ref": "agent/fix", "sha": "abc"}, "base": {"ref": "main"}}),
        ("GET", "/repos/acme/widgets/pulls/3/files"): (200, [
            {"status": "modified", "additions": 1, "deletions": 1, "filename": "calc.py"}]),
        ("GET", "/repos/acme/widgets/commits/abc/check-runs"): (200, {"check_runs": [
            {"name": "tests", "status": "completed", "conclusion": "failure"}]}),
    })
    out = github.github_get_pull_request.invoke({"repo": "acme/widgets", "number": 3})
    assert "#3 Fix add [open draft]" in out and "+1/-1  calc.py" in out and "tests: completed/failure" in out


def test_create_pull_request_updates_existing_pr(remote_repo, monkeypatch):
    seen = _mock(monkeypatch, {
        ("GET", "/repos/acme/widgets/pulls"): (200, [{"html_url": "https://github.test/acme/widgets/pull/3"}]),
    })
    clone_repository.invoke({"repo": "acme/widgets"}, config=CONFIG)
    replace_in_file.invoke({"path": "calc.py", "old_text": "a - b", "new_text": "a + b"}, config=CONFIG)
    out = github.github_create_pull_request.invoke(
        {"title": "Fix add()", "body": "", "branch_name": "fix"}, config=CONFIG)
    assert out == "Pushed a new commit to existing PR: https://github.test/acme/widgets/pull/3"
    assert not any(r.method == "POST" for r in seen)
    assert seen[0].url.params["head"] == "acme:agent/fix"
