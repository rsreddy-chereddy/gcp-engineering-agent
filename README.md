# GCP Engineering Agent (v3)

An all-purpose engineering agent you talk to in a web chat or a terminal. It plans the work,
clones your GitHub repos, reads and edits code, installs dependencies in an isolated virtualenv,
runs tests and linters, gets an independent code review, opens **draft** pull requests, diagnoses
red CI, and investigates GCP (BigQuery, Cloud Storage, Cloud Logging). It remembers your
preferences between conversations, and every action with side effects waits for your approval.
You can **talk to it**: speak a task, hear the answer, and approve actions by voice.
It runs on Cloud Run behind Identity-Aware Proxy.

It grows out of the code in this folder:

| Source | What was reused |
|---|---|
| `AI-Travel-Planning-App-using-LangGraph-and-MCP` | LangGraph `StateGraph`, `MultiServerMCPClient` MCP config, Postgres checkpointer, Groq default model |
| ChatGPT share ("Build AI Agent Code") | The requirements (GCP, existing agentic repo, all-purpose engineering agent, web chat); read-only GitHub/GCP tools; SQL guard; "untrusted data" prompt rules; Cloud Run + Secret Manager deployment |
| `ai-agents-for-beginners` lessons | Tool use (04), trustworthy agents and human-in-the-loop (06), planning (07), multi-agent reviewer (08), production (10), MCP (11), context engineering (12), memory (13), securing agents (18) |

## Architecture

```
 Web chat (SSE) ─┐                     ┌──────────────────────── LangGraph ────────────────────────┐
 CLI ────────────┼─► FastAPI / runner ─►  agent (LLM + memory notes + compacted history)          │
                 │   IAP / token auth  │     │ tool calls?                                         │
                 │   per-thread lock   │     ├── needs approval ──► interrupt ──► you: ✅ / ❌       │
                 │   audit log         │     ▼                                    │                │
                 │                     │   tools ◄────────────────────────────────┘                │
                 │                     │   plan · memory · reviewer sub-agent · workspace · GitHub │
                 │                     │   · BigQuery/GCS/Logging · MCP                            │
                 │                     └──── checkpointer (threads) + store (memories) ────────────┘
                 └──── Postgres / Cloud SQL when DATABASE_URL is set, in-memory otherwise
```

A typical coding task runs like this:
1. `update_plan` publishes a checklist.
2. `clone_repository`, `search_code` and `read_file` gather context.
3. `setup_python_env` installs dependencies (✅ approval).
4. `run_command` runs `pytest` and shows the failure (✅ approval).
5. `replace_in_file` makes the edit.
6. `run_command` runs the tests again and they pass.
7. `request_code_review` gets findings from an independent reviewer model.
8. `github_create_pull_request` opens a draft PR (✅ approval).
9. If CI goes red, `github_ci_failures` shows why, the agent fixes it, and pushes to the same PR.

## File structure

```
gcp-engineering-agent/
├── app/
│   ├── main.py            FastAPI: SSE + JSON chat/approve, threads, memories, locks, workspace janitor
│   ├── runner.py          One turn → events (token, message, tool_start/end, approval, done); history view
│   ├── graph.py           LangGraph graph, system prompt, context compaction, persistence, AgentRuntime
│   ├── cli.py             Terminal chat with the same runtime (approvals prompt inline)
│   ├── auth.py            IAP JWT verification / bearer token, ALLOWED_USERS, rate limit on agent turns
│   ├── audit.py           Structured JSON audit events → Cloud Logging
│   ├── voice.py           Groq Whisper transcription, speakable-text extraction, Google TTS
│   ├── config.py          All settings from environment variables
│   ├── security.py        Path sandbox, read-only SQL guard, command allow-list, env scrubbing, redaction
│   ├── static/index.html  Web UI: conversations, memory panel, live plan, streaming, approval cards
│   └── tools/
│       ├── __init__.py    Tool registry + approval policy
│       ├── agent.py       update_plan, save_memory, delete_memory, request_code_review (sub-agent)
│       ├── workspace.py   clone, list, read, search, write, replace, diff, setup_python_env, run_command
│       ├── github.py      issues, PRs (+files, checks), CI failure logs, comment, create/update draft PR
│       ├── gcp.py         BigQuery (dry-run + byte budget), GCS (allow-listed), Cloud Logging
│       └── mcp.py         Optional MCP servers (same config shape as the travel app)
├── tests/                 61 tests, plus a Postgres persistence test (runs when TEST_DATABASE_URL is set)
├── deploy/
│   ├── setup_gcp.sh       Service account, IAM, Secret Manager, optional Cloud SQL, Cloud Run, IAP
│   └── cloudbuild.yaml    Cloud Build CI/CD: lint + test → build → push → deploy
├── .github/workflows/ci.yml   GitHub Actions with a Postgres service: lint, tests, docker build
└── Dockerfile · requirements.txt · requirements-dev.txt · pyproject.toml · .env.example
```

## Voice chat

```
🎙 mic ──► MediaRecorder + silence detection ──► POST /api/voice/transcribe ──► Groq Whisper ─┐
            (or the browser's SpeechRecognition when no Groq key)                             │
                                                                                               ▼
🔊 speaker ◄── browser speechSynthesis  or  POST /api/voice/speak (Google TTS) ◄── agent turn (voice=true)
```

- **Talk:** click 🎙 (or press Ctrl/⌘+M) and speak. Recording stops on its own after about 1.4 s of
  silence, the speech is transcribed, and the text is sent as a chat message.
  Whisper is primed with engineering terms and your repo names, so "pytest", "BigQuery" and "PR" come through correctly.
- **Spoken answers:** voice turns tell the agent to start with 1–3 plain sentences meant to be heard, then
  `---`, then code and details for the screen. Only the part before `---` is read aloud. Code is summarised as
  "code shown on screen", and links as "a link on screen".
- **Hands-free:** after each spoken reply, the agent listens again. Click the speaker button to interrupt it, or start typing.
- **Approvals by voice:** when an approval card is showing, say **"approve"** or **"go ahead"** (the whole sentence, nothing
  else), or say **"reject, &lt;reason&gt;"**. Anything else is not treated as approval, so "approve but also delete main" does
  nothing, and the agent asks again.

| Setting | Options | Cost / setup |
|---|---|---|
| `VOICE_STT_PROVIDER` | `auto` (Groq if `GROQ_API_KEY` is set) · `groq` · `browser` | Groq Whisper: same key as the LLM, very cheap. Browser: free; Chrome/Edge/Safari only |
| `VOICE_TTS_PROVIDER` | `browser` · `google` | Browser voices are free. Google Cloud TTS sounds natural and uses the Cloud Run service account; enable `texttospeech.googleapis.com` |
| `VOICE_TTS_VOICE`, `VOICE_LANGUAGE` | e.g. `en-US-Neural2-F`, `en-IN`, `hi-IN` | Any [Google voice name](https://cloud.google.com/text-to-speech/docs/voices) |

The microphone only works on `localhost` or HTTPS, so Cloud Run is fine. If you deploy with a non-Groq
LLM and still want Whisper, also add a `GROQ_API_KEY` secret.

## Tools and permissions

| Tool | What it does | Approval |
|---|---|---|
| `update_plan` | Live checklist shown at the top of the chat | no |
| `save_memory`, `delete_memory` | Long-term notes per user (you can review and delete them in the sidebar) | no |
| `request_code_review` | Separate reviewer prompt critiques the diff and returns a verdict | no |
| `clone_repository`, `list_files`, `read_file`, `search_code`, `git_diff` | Inspect an allow-listed repo | no |
| `write_file`, `replace_in_file` | Edit files **in the sandbox checkout only** | no |
| `setup_python_env` | Virtualenv next to the checkout; installs `requirements*.txt` or `pyproject` | **always** |
| `run_command` | Allow-listed commands only (pytest, ruff, mypy, npm ci/test/lint/build, terraform init/fmt/validate, dbt, make test/lint). No shell, no credentials in the environment | **yes** (configurable) |
| `github_list_issues`, `github_get_issue`, `github_list_pull_requests`, `github_get_pull_request`, `github_ci_failures` | Read GitHub, including the tail of failed Actions logs | no |
| `github_create_pull_request` | Commit → push `agent/<name>` → open a **draft** PR, or push to the PR already open for that branch. Never pushes to the base branch | **always** |
| `github_comment` | Comment on an issue or PR | **always** |
| `bigquery_list_tables`, `bigquery_describe_table`, `bigquery_query` | SELECT/WITH only; dry-run first; refused above `BQ_MAX_BYTES_BILLED` | no |
| `gcs_list_objects`, `cloud_logging_search` | Allow-listed buckets; logs up to 7 days back | no |
| MCP tools | Anything from `MCP_SERVERS_JSON` | **yes**, unless listed in `MCP_READONLY_TOOLS` |

## Security controls

- **Identity:** IAP protects Cloud Run. The app also verifies the signed IAP JWT and checks
  `ALLOWED_USERS`. Locally, a bearer token is used instead.
- **Isolation per user:** threads, workspaces and memories are keyed by a hash of the user.
  Another user can't list or resume your conversation even if they use the same thread id, and a test covers this.
- **Human in the loop:** risky calls pause the graph with LangGraph `interrupt`. The UI and CLI show the exact
  arguments. A rejection, with its reason, goes back to the agent, which is told not to retry.
- **Sandbox:** blocks path traversal, symlink escapes and `.git` access. Commands run without a shell,
  from an allow-list, with a timeout, and without the agent's API keys. Package specs given to `setup_python_env` are
  validated, so options like `--index-url` are rejected.
- **Least privilege on GCP:** access is read-only through the runtime service account (no JSON keys),
  with a BigQuery byte budget. The GitHub token is a fine-grained PAT for the allow-listed repos only,
  passed per command and never written into git config.
- **Leak prevention:** configured secret values and known token formats are redacted from tool output, replies
  and audit logs. Provider errors are never sent to the browser. The UI escapes all HTML before rendering Markdown.
- **Prompt injection:** repo files, issues, CI logs, query results, MCP output and memories are treated as
  untrusted data. The real guarantees come from code and IAM, not the prompt.
- **Operations:** a per-thread lock prevents concurrent turns on the same thread; agent turns are rate-limited per user;
  `MAX_AGENT_STEPS` caps each turn; idle workspaces are deleted after `WORKSPACE_TTL_HOURS`. Audit events (chat, tool_call,
  approval, deletions) go to Cloud Logging. Query them with `jsonPayload.component="audit"`.

## Run locally

```bash
cd gcp-engineering-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then edit it
```

Minimum `.env`:

```
LLM_MODEL=groq:openai/gpt-oss-120b      # or anthropic:claude-sonnet-5-5, openai:gpt-5, google_vertexai:gemini-2.5-pro
GROQ_API_KEY=...
APP_API_TOKEN=<python -c "import secrets;print(secrets.token_urlsafe(32))">
GITHUB_TOKEN=github_pat_...
GITHUB_ALLOWED_REPOS=your-user/your-repo
GOOGLE_CLOUD_PROJECT=your-project            # optional; then: gcloud auth application-default login
DATABASE_URL=postgresql://localhost/agent    # optional; keeps chats + memories across restarts
```

**Web:** `uvicorn app.main:app --reload --port 8000`, then open http://localhost:8000.

**Terminal:** `python -m app.cli` (or `python -m app.cli <thread-id>` to resume a conversation).

**GitHub token** (fine-grained, *only select repositories*): Contents R/W, Pull requests R/W,
Issues R/W, Actions R, Checks R, Metadata R.

> **Model choice:** Groq's `openai/gpt-oss-120b` is fast and cheap (Llama 3.3 70B, which the travel app used, has been retired by Groq). Long
> multi-step coding tasks with many tools work noticeably better on a frontier model, and switching
> only means changing `LLM_MODEL` and the matching API key.

## Test

```bash
pytest                                                    # 61 tests, no network or credentials
TEST_DATABASE_URL=postgresql://localhost/agent_test pytest   # + Postgres restart/persistence test
ruff check app tests
```

The tests use a scripted fake LLM and a real local bare git repository as the "GitHub" remote.
They cover:
- the full fix cycle: clone → failing test → edit → passing test → diff → branch push and PR payload, plus updating an existing PR;
- approve, reject and 409 paths, over both the JSON and SSE APIs;
- the reviewer sub-agent;
- memory saving and injection into the prompt;
- the thread list, history and deletion;
- user isolation under IAP and `ALLOWED_USERS`;
- the CLI approval loop;
- venv isolation and package-spec validation;
- CI log extraction;
- the SQL, path, command and secret guards;
- context compaction and workspace cleanup.

## Deploy to GCP (Cloud Run + IAP)

```bash
PROJECT_ID=my-project REGION=us-central1 \
GITHUB_ALLOWED_REPOS=your-user/your-repo \
ALLOWED_USERS=you@gmail.com \
LLM_MODEL=groq:openai/gpt-oss-120b LLM_KEY_NAME=GROQ_API_KEY \
CLOUD_SQL_INSTANCE=my-project:us-central1:agent-db \
./deploy/setup_gcp.sh
```

`CLOUD_SQL_INSTANCE` is optional. Without it, conversations and memories are lost when the service restarts.

The script:
1. enables the APIs;
2. creates the `engineering-agent-sa` service account with BigQuery jobUser + dataViewer and logging.viewer,
   objectViewer on the allow-listed buckets only, and `cloudsql.client` if you use Cloud SQL;
3. prompts for the secrets and stores them in Secret Manager. For Cloud SQL, the `agent-db-url` value is
   `postgresql://USER:PASSWORD@/DB?host=/cloudsql/INSTANCE`;
4. deploys with `--no-allow-unauthenticated`, session affinity and a 60-minute timeout for long streamed turns;
5. turns on IAP and grants access to `ALLOWED_USERS`.

To create the Cloud SQL instance first:
```bash
gcloud sql instances create agent-db --database-version=POSTGRES_16 --tier=db-g1-small --region=us-central1
gcloud sql databases create agent --instance=agent-db
gcloud sql users create agent --instance=agent-db --password='<strong-password>'
```

**CI/CD:** create a Cloud Build trigger that uses `deploy/cloudbuild.yaml` (instructions at the top of the file).
GitHub Actions runs lint, the tests against Postgres, and a Docker build on every PR.

## Known limitations

- **One instance:** checkouts live on the Cloud Run instance's `/tmp`, so the service runs with
  `--max-instances 1`. To scale out, run each task in a Cloud Run Job or keep workspaces on a GCS volume.
- **Repo code runs in the agent's container:** `run_command` and `setup_python_env` execute repository code there. They have no credentials
  and need approval, but for untrusted repos you should move execution into a separate sandbox (Cloud Run Jobs / Cloud Build).
- **Memory search:** memories are injected as a list (up to 200 per user), not searched semantically. For thousands of notes,
  configure the LangGraph store with an embedding index.
- **Streaming redaction:** streamed tokens are redacted only in the final message. The model only ever sees redacted
  tool output, so this matters only if a secret is typed into the chat itself.
