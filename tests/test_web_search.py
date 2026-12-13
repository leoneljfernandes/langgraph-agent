"""Servidor MCP de búsqueda web: cascada de motores y filtrado de URLs (sin red)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.agent.nodes import web_search as node
from backend.mcp import client as mcp_client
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


def test_query_is_cleaned_and_limit_clamped(monkeypatch):
    setup(monkeypatch, {"bing": GOOD})
    ws.search_web("¿Cuál es la última versión?", max_results=99)
    assert FakeDDGS.calls[0][1] == "Cuál es la última versión"


EXPECTED = {"title": "Releases", "snippet": "v1", "url": "https://github.com/langchain-ai/langgraph/releases"}


def test_tool_returns_structured_results_in_process(monkeypatch):
    setup(monkeypatch, {"bing": GOOD})
    res = asyncio.run(ws.mcp.call_tool("web_search", {"query": "x"}))
    assert res.structured_content == {"results": [EXPECTED]}


def test_tool_returns_empty_list_when_no_engine_answers(monkeypatch):
    setup(monkeypatch, {"bing": RuntimeError("x"), "yahoo": RuntimeError("y"), "auto": RuntimeError("z")})
    assert ws.web_search("x").results == []


def run_node(monkeypatch, call_tool):
    monkeypatch.setattr(node, "get_mcp_client", lambda: SimpleNamespace(call_tool=call_tool))
    return asyncio.run(node.web_search_node({"question": "x"}))


def test_node_maps_structured_content(monkeypatch):
    async def call_tool(**kw):
        return {"results": [EXPECTED]}

    assert run_node(monkeypatch, call_tool) == {"web_results": [EXPECTED]}


def test_node_returns_empty_on_tool_error(monkeypatch, caplog):
    async def call_tool(**kw):
        raise mcp_client.MCPToolError("boom")

    assert run_node(monkeypatch, call_tool) == {"web_results": []}
    assert "boom" in caplog.text


def client_with_session(call_tool):
    manager = mcp_client.MCPClientManager()
    manager._connections["web-search"] = SimpleNamespace(session=SimpleNamespace(call_tool=call_tool))
    return manager


def call(manager):
    return asyncio.run(manager.call_tool("web-search", "web_search", {"query": "x"}))


def tool_result(structured=None, is_error=False, text=""):
    async def call_tool(name, arguments):
        return SimpleNamespace(
            structured_content=structured, is_error=is_error, content=[SimpleNamespace(text=text)]
        )

    return call_tool


def test_client_returns_structured_content():
    assert call(client_with_session(tool_result({"results": []}))) == {"results": []}


def test_client_raises_when_server_not_connected():
    with pytest.raises(mcp_client.MCPToolError, match="no conectado"):
        call(mcp_client.MCPClientManager())


@pytest.mark.parametrize(
    "fake, message",
    [
        (tool_result({"results": []}, is_error=True, text="motor roto"), "motor roto"),
        (tool_result(None), "sin contenido estructurado"),
    ],
)
def test_client_raises_on_bad_result(fake, message):
    with pytest.raises(mcp_client.MCPToolError, match=message):
        call(client_with_session(fake))


def test_client_wraps_transport_errors():
    async def broken(name, arguments):
        raise ConnectionError("pipe cerrado")

    with pytest.raises(mcp_client.MCPToolError, match="pipe cerrado"):
        call(client_with_session(broken))
