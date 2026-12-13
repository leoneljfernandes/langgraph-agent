"""MCP Server: Web Search (metabuscador `ddgs`).

Ejecución:
    uv run python -m backend.mcp.servers.web_search
"""

from __future__ import annotations

import logging

from ddgs import DDGS
from mcp.server import MCPServer

logger = logging.getLogger(__name__)

mcp = MCPServer("web-search")

# Motores a probar en orden. Con `auto` o con un solo motor la búsqueda falla o se
# degrada con frecuencia (rate limits); algunos motores (google, yandex) devuelven
# enlaces de redirección relativos ("/go/v1/..."), inútiles como cita.
_BACKENDS = ("bing", "yahoo", "auto")


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Busca en la web y devuelve resultados con URL absoluta (http/https).

    Prueba varios motores hasta obtener resultados válidos; devuelve [] si ninguno responde.
    """
    max_results = max(1, min(max_results, 10))
    query = query.replace("¿", "").replace("?", "").strip()

    for backend in _BACKENDS:
        try:
            raw = DDGS().text(query, max_results=max_results, backend=backend)
        except Exception as e:  # DDGSException: "No results found", timeouts, rate limit…
            logger.warning("web_search: motor %s falló: %s", backend, e)
            continue
        results = [r for r in raw if str(r.get("href", "")).startswith(("http://", "https://"))]
        if results:
            return results
    return []


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for current information.

    Args:
        query: The search query.
        max_results: Maximum number of results to return (1-10).

    Returns:
        Formatted search results with title, snippet, and URL.
    """
    results = search_web(query, max_results)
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
