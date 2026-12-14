from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore

from app.config import Settings
from app.tools.agent import make_agent_tools
from app.tools.gcp import GCP_TOOLS
from app.tools.github import GITHUB_TOOLS
from app.tools.workspace import WORKSPACE_TOOLS

# Actions with effects outside the conversation's sandbox always pause for a human.
ALWAYS_APPROVE = {"github_create_pull_request", "github_comment", "setup_python_env"}


def build_tools(
    settings: Settings, llm: BaseChatModel, store: BaseStore, mcp_tools: list | None = None
) -> tuple[list, set[str]]:
    """Return (tools, names of tools that need user approval before running)."""
    mcp_tools = mcp_tools or []
    tools = [*make_agent_tools(llm, store), *WORKSPACE_TOOLS, *GITHUB_TOOLS, *GCP_TOOLS, *mcp_tools]
    approval = set(ALWAYS_APPROVE)
    if settings.commands_require_approval:
        approval.add("run_command")
    approval |= {t.name for t in mcp_tools if t.name not in settings.mcp_readonly_tools}
    return tools, approval
