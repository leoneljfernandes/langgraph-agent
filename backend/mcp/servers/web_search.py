"""MCP Server: Web Search (metabuscador `ddgs`).

Ejecución:
    uv run python -m backend.mcp.servers.web_search                               # stdio
    uv run python -m backend.mcp.servers.web_search --transport streamable-http   # HTTP en /mcp
"""

from __future__ import annotations

import argparse
import logging

from ddgs import DDGS
from mcp.server import MCPServer
from pydantic import BaseModel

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


class WebResult(BaseModel):
    title: str
    snippet: str
    url: str


class WebSearchResponse(BaseModel):
    results: list[WebResult]


@mcp.tool(structured_output=True)
def web_search(query: str, max_results: int = 5) -> WebSearchResponse:
    """Search the web for current information.

    Args:
        query: The search query.
        max_results: Maximum number of results to return (1-10).

    Returns:
        Search results with title, snippet, and URL (empty list if nothing was found).
    """
    return WebSearchResponse(
        results=[
            WebResult(title=r.get("title") or "Sin título", snippet=r.get("body") or "", url=r["href"])
            for r in search_web(query, max_results)
        ]
    )


def main(argv: list[str] | None = None) -> None:
    """Arranca el servidor por stdio (default) o streamable HTTP (endpoint /mcp)."""
    parser = argparse.ArgumentParser(description="Servidor MCP de búsqueda web")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.transport == "stdio":
        mcp.run("stdio")
    else:
        mcp.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
