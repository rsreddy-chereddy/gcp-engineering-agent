"""GitHub REST tools. Reads are free; pushing, opening PRs and commenting require user approval."""
import re

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.config import get_settings
from app.tools.workspace import git, load_meta, repo_dir

# Tests swap this for an httpx.MockTransport.
transport: httpx.BaseTransport | None = None


def _client() -> httpx.Client:
    settings = get_settings()
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    # httpx drops the Authorization header on cross-origin redirects (e.g. log downloads).
    return httpx.Client(base_url=settings.github_api_url, headers=headers, timeout=30,
                        transport=transport, follow_redirects=True)


def _check_repo(repo: str) -> str:
    repo = repo.strip().lower()
    if repo not in get_settings().github_allowed_repos:
        raise ValueError(f"Repository '{repo}' is not allow-listed.")
    return repo


@tool
def github_list_issues(repo: str, state: str = "open", limit: int = 20) -> str:
    """List issues (not PRs) in an allow-listed repo. state: open | closed | all."""
    repo = _check_repo(repo)
    with _client() as c:
        r = c.get(f"/repos/{repo}/issues", params={"state": state, "per_page": min(limit, 50)})
        r.raise_for_status()
    rows = [f"#{i['number']} [{i['state']}] {i['title']}" for i in r.json() if "pull_request" not in i]
    return "\n".join(rows) or "No issues."


@tool
def github_get_issue(repo: str, number: int) -> str:
    """Read an issue or PR description and its latest comments from an allow-listed repo."""
    repo = _check_repo(repo)
    with _client() as c:
        issue = c.get(f"/repos/{repo}/issues/{number}")
        issue.raise_for_status()
        comments = c.get(f"/repos/{repo}/issues/{number}/comments", params={"per_page": 20})
        comments.raise_for_status()
    data = issue.json()
    parts = [f"#{data['number']} {data['title']} [{data['state']}]\n\n{data.get('body') or ''}"]
    parts += [f"--- {cm['user']['login']}:\n{cm['body']}" for cm in comments.json()]
    return "\n\n".join(parts)[:15_000]


@tool
def github_list_pull_requests(repo: str, state: str = "open", limit: int = 20) -> str:
    """List pull requests in an allow-listed repo. state: open | closed | all."""
    repo = _check_repo(repo)
    with _client() as c:
        r = c.get(f"/repos/{repo}/pulls", params={"state": state, "per_page": min(limit, 50)})
        r.raise_for_status()
    rows = [f"#{p['number']} [{p['state']}] {p['title']} ({p['head']['ref']} -> {p['base']['ref']})" for p in r.json()]
    return "\n".join(rows) or "No pull requests."


@tool
def github_get_pull_request(repo: str, number: int) -> str:
    """Read a PR: description, changed files and the status of its CI checks."""
    repo = _check_repo(repo)
    with _client() as c:
        pr = c.get(f"/repos/{repo}/pulls/{number}")
        pr.raise_for_status()
        data = pr.json()
        files = c.get(f"/repos/{repo}/pulls/{number}/files", params={"per_page": 100})
        files.raise_for_status()
        checks = c.get(f"/repos/{repo}/commits/{data['head']['sha']}/check-runs", params={"per_page": 50})
    lines = [
        f"#{data['number']} {data['title']} [{data['state']}{' draft' if data.get('draft') else ''}]",
        f"{data['head']['ref']} -> {data['base']['ref']}  mergeable={data.get('mergeable')}",
        "", (data.get("body") or "")[:4000], "", "Files:",
    ]
    lines += [f"  {f['status']:<9} +{f['additions']}/-{f['deletions']}  {f['filename']}" for f in files.json()]
    if checks.status_code == 200:
        lines += ["", "Checks:"] + [
            f"  {r['name']}: {r['status']}/{r.get('conclusion')}" for r in checks.json().get("check_runs", [])
        ]
    return "\n".join(lines)[:15_000]


FAILED = {"failure", "timed_out", "cancelled", "action_required", "startup_failure"}


@tool
def github_ci_failures(repo: str, ref: str) -> str:
    """Show failed CI checks for a branch name or commit SHA, with the tail of failed GitHub Actions job logs.

    Use this to diagnose a red PR: pass the PR's head branch.
    """
    repo = _check_repo(repo)
    with _client() as c:
        r = c.get(f"/repos/{repo}/commits/{ref}/check-runs", params={"per_page": 100})
        r.raise_for_status()
        runs = r.json().get("check_runs", [])
        failed = [run for run in runs if run.get("conclusion") in FAILED]
        if not failed:
            states = ", ".join(f"{run['name']}={run.get('conclusion') or run['status']}" for run in runs)
            return f"No failed checks on {ref}. {states or 'No checks found.'}"
        parts = []
        for run in failed[:3]:
            part = f"=== {run['name']}: {run.get('conclusion')}\n{(run.get('output') or {}).get('summary') or ''}"
            if (run.get("app") or {}).get("slug") == "github-actions":
                logs = c.get(f"/repos/{repo}/actions/jobs/{run['id']}/logs")
                if logs.status_code == 200:
                    part += "\n--- last 150 log lines:\n" + "\n".join(logs.text.splitlines()[-150:])
            parts.append(part)
    more = f"\n({len(failed) - 3} more failed checks not shown)" if len(failed) > 3 else ""
    return ("\n\n".join(parts) + more)[:20_000]


@tool
def github_comment(repo: str, number: int, body: str) -> str:
    """Post a comment on an issue or pull request. Requires user approval."""
    repo = _check_repo(repo)
    with _client() as c:
        r = c.post(f"/repos/{repo}/issues/{number}/comments",
                   json={"body": body + "\n\n_Posted by the engineering agent after user approval._"})
    if r.status_code >= 400:
        return f"Commenting failed ({r.status_code}): {r.text[:500]}"
    return f"Comment posted: {r.json().get('html_url')}"


@tool
def github_create_pull_request(title: str, body: str, branch_name: str, config: RunnableConfig) -> str:
    """Commit all workspace changes to 'agent/<branch_name>', push it, and open a DRAFT PR.

    If an open PR already exists for that branch, the new commit is pushed to it instead (use the same
    branch_name to iterate on a PR, e.g. after fixing CI). Requires user approval. Never pushes to the base branch.
    """
    settings = get_settings()
    meta = load_meta(config)
    root = repo_dir(config)
    repo, base = meta["repo"], meta["base_branch"]
    slug = re.sub(r"[^a-z0-9._-]+", "-", branch_name.lower()).strip("-.")[:60] or "change"
    branch = f"agent/{slug}"

    git(["checkout", "-B", branch], root)
    git(["add", "-A"], root)
    if not git(["diff", "--cached", "--name-only"], root).stdout.strip():
        return "Nothing to commit: the workspace has no changes."
    git([
        "-c", f"user.name={settings.git_author_name}", "-c", f"user.email={settings.git_author_email}",
        "commit", "-m", title,
    ], root)
    git(["push", "--set-upstream", "origin", branch], root, auth=True)

    with _client() as c:
        existing = c.get(f"/repos/{repo}/pulls",
                         params={"head": f"{repo.split('/')[0]}:{branch}", "state": "open"})
        if existing.status_code == 200 and existing.json():
            return f"Pushed a new commit to existing PR: {existing.json()[0].get('html_url')}"
        r = c.post(f"/repos/{repo}/pulls", json={
            "title": title, "body": body + "\n\n_Opened by the engineering agent after user approval._",
            "head": branch, "base": base, "draft": True,
        })
    if r.status_code >= 400:
        return f"Branch {branch} pushed, but creating the PR failed ({r.status_code}): {r.text[:500]}"
    return f"Opened draft PR: {r.json().get('html_url')}"


GITHUB_TOOLS = [
    github_list_issues, github_get_issue, github_list_pull_requests, github_get_pull_request,
    github_ci_failures, github_comment, github_create_pull_request,
]
