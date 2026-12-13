"""Web Search node: busca información actual en la web via MCP.

Usa el servidor MCP web-search para obtener resultados de DuckDuckGo.
"""

from __future__ import annotations

from backend.agent.state import AgentState
from backend.mcp.client import get_mcp_client


async def web_search_node(state: AgentState) -> AgentState:
    """Busca en la web información actual sobre la pregunta."""
    question = state["question"]

    client = get_mcp_client()
    result = await client.call_tool(
        server_name="web-search",
        tool_name="web_search",
        arguments={"query": question, "max_results": 5},
    )

    # Armar resultados estructurados
    web_results = []
    if result and not result.startswith("Error") and not result.startswith("No se encontraron"):
        lines = result.strip().split("\n")
        current = {}
        for line in lines:
            line = line.strip()
            if not line:
                if current:
                    web_results.append(current)
                    current = {}
                continue
            # Formato: "1. Título\n   snippet\n   url"
            if len(line) > 0 and line[0].isdigit() and ". " in line[:4]:
                if current:
                    web_results.append(current)
                current = {"title": line.split(". ", 1)[1], "snippet": "", "url": ""}
            elif line.startswith("http"):
                current["url"] = line
            elif current:
                current["snippet"] = (current.get("snippet", "") + " " + line).strip()

        if current:
            web_results.append(current)

    # Update parcial: corre en paralelo con rag_tool (ver comentario allí).
    return {"web_results": web_results}
