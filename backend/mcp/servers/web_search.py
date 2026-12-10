"""MCP Server: Web Search via DuckDuckGo.

Ejecución:
    uv run python -m backend.mcp.servers.web_search
"""

from __future__ import annotations

from mcp.server import MCPServer
from duckduckgo_search import DDGS

mcp = MCPServer("web-search")


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for current information using DuckDuckGo.

    Args:
        query: The search query.
        max_results: Maximum number of results to return (1-10).

    Returns:
        Formatted search results with title, snippet, and URL.
    """
    max_results = max(1, min(max_results, 10))
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        return f"Error al buscar en la web: {e}"

    if not results:
        return "No se encontraron resultados."

    lines = []
    for i, r in enumerate(results, start=1):
        title = r.get("title", "Sin título")
        snippet = r.get("body", "")
        url = r.get("href", "")
        lines.append(f"{i}. {title}\n   {snippet}\n   {url}\n")

    return "\n".join(lines)


def main():
    import asyncio
    asyncio.run(mcp.run_stdio_async())


if __name__ == "__main__":
    main()
