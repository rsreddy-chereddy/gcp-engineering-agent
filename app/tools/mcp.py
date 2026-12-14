"""Optional MCP servers, configured the same way as the travel-planner repo's MultiServerMCPClient.

MCP_SERVERS_JSON example:
  {"tavily": {"transport": "streamable_http", "url": "https://mcp.tavily.com/mcp/?tavilyApiKey=..."}}
"""
import json
import logging

from app.config import Settings

log = logging.getLogger(__name__)


async def load_mcp_tools(settings: Settings) -> list:
    if not settings.mcp_servers_json:
        return []
    from langchain_mcp_adapters.client import MultiServerMCPClient

    try:
        client = MultiServerMCPClient(json.loads(settings.mcp_servers_json))
        tools = await client.get_tools()
    except Exception:
        log.exception("Failed to load MCP tools; continuing without them.")
        return []
    log.info("Loaded MCP tools: %s", [t.name for t in tools])
    return tools
