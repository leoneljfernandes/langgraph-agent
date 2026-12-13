"""Web Search node: busca información actual en la web via MCP.

Usa el servidor MCP web-search para obtener resultados de DuckDuckGo.
"""

from __future__ import annotations

import logging

from backend.agent.state import AgentState
from backend.mcp.client import MCPToolError, get_mcp_client

logger = logging.getLogger(__name__)


async def web_search_node(state: AgentState) -> AgentState:
    """Busca en la web información actual sobre la pregunta."""
    question = state["question"]

    client = get_mcp_client()
    try:
        structured = await client.call_tool(
            server_name="web-search",
            tool_name="web_search",
            arguments={"query": question, "max_results": 5},
        )
    except MCPToolError as e:
        # Sin web seguimos respondiendo con lo que haya (RAG o el modelo).
        logger.warning("web_search: sin resultados web: %s", e)
        return {"web_results": []}

    web_results = [
        {"title": r["title"], "snippet": r["snippet"], "url": r["url"]} for r in structured["results"]
    ]

    # Update parcial: corre en paralelo con rag_tool (ver comentario allí).
    return {"web_results": web_results}
