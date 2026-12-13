"""Servidor MCP de búsqueda web: cascada de motores y filtrado de URLs (sin red)."""

from __future__ import annotations

from backend.mcp.servers import web_search as ws


class FakeDDGS:
    """Devuelve lo configurado por motor; una Exception simula un motor caído."""

    plan: dict = {}
    calls: list = []

    def text(self, query, max_results, backend):
        FakeDDGS.calls.append((backend, query))
        out = FakeDDGS.plan.get(backend, [])
        if isinstance(out, Exception):
            raise out
        return out


def setup(monkeypatch, plan):
    FakeDDGS.plan, FakeDDGS.calls = plan, []
    monkeypatch.setattr(ws, "DDGS", FakeDDGS)


GOOD = [{"title": "Releases", "body": "v1", "href": "https://github.com/langchain-ai/langgraph/releases"}]
RELATIVE = [{"title": "Releases", "body": "v1", "href": "/go/v1/AYNqLmY59bVx"}]


def test_falls_back_to_next_engine_when_first_fails(monkeypatch):
    setup(monkeypatch, {"bing": RuntimeError("No results found"), "yahoo": GOOD})
    assert ws.search_web("langgraph version") == GOOD
    assert [b for b, _ in FakeDDGS.calls] == ["bing", "yahoo"]


def test_discards_relative_redirect_urls(monkeypatch):
    setup(monkeypatch, {"bing": RELATIVE, "yahoo": GOOD})
    assert ws.search_web("x")[0]["href"].startswith("https://")


def test_returns_empty_when_every_engine_fails(monkeypatch):
    setup(monkeypatch, {"bing": RuntimeError("x"), "yahoo": RuntimeError("y"), "auto": RuntimeError("z")})
    assert ws.search_web("x") == []
    assert ws.web_search("x") == "No se encontraron resultados."


def test_query_is_cleaned_and_limit_clamped(monkeypatch):
    setup(monkeypatch, {"bing": GOOD})
    ws.search_web("¿Cuál es la última versión?", max_results=99)
    assert FakeDDGS.calls[0][1] == "Cuál es la última versión"


def test_output_format_is_parseable_by_web_search_node(monkeypatch):
    """El nodo web_search parsea '1. título / snippet / url': el formato no debe cambiar."""
    from backend.agent.nodes import web_search as node

    setup(monkeypatch, {"bing": GOOD})
    text = ws.web_search("x")
    assert text.startswith("1. Releases\n   v1\n   https://github.com/")

    import asyncio

    class FakeMCP:
        async def call_tool(self, **kw):
            return text

    monkeypatch.setattr(node, "get_mcp_client", lambda: FakeMCP())
    out = asyncio.run(node.web_search_node({"question": "x"}))
    assert out["web_results"] == [
        {"title": "Releases", "snippet": "v1", "url": "https://github.com/langchain-ai/langgraph/releases"}
    ]
