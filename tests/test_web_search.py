"""Servidor MCP de búsqueda web: cascada de motores y filtrado de URLs (sin red)."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from types import SimpleNamespace

import pytest
import uvicorn
from mcp.server import MCPServer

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


# ── Transporte HTTP ─────────────────────────────────────────


def capture(monkeypatch, obj, name):
    calls = []
    monkeypatch.setattr(obj, name, lambda *args, **kwargs: calls.append((args, kwargs)))
    return calls


def test_main_defaults_to_stdio(monkeypatch):
    calls = capture(monkeypatch, ws.mcp, "run")
    ws.main([])
    assert calls == [(("stdio",), {})]


def test_main_http_transport(monkeypatch):
    calls = capture(monkeypatch, ws.mcp, "run")
    ws.main(["--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8100"])
    assert calls == [(("streamable-http",), {"host": "0.0.0.0", "port": 8100})]


@pytest.mark.parametrize("value, expected", [("http://x/mcp", "http://x/mcp"), ("", None), (None, None)])
def test_server_def_uses_url_from_env(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("MCP_WEB_SEARCH_URL", raising=False)
    else:
        monkeypatch.setenv("MCP_WEB_SEARCH_URL", value)
    assert mcp_client.MCPClientManager()._servers[0].url == expected


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.asynccontextmanager
async def http_server(monkeypatch, port=None):
    """Servidor MCP real en loopback; apunta MCP_WEB_SEARCH_URL a él."""
    port = port or free_port()
    monkeypatch.setenv("MCP_WEB_SEARCH_URL", f"http://127.0.0.1:{port}/mcp")
    # streamable_http_app() reutiliza el session manager, que solo puede arrancar una vez
    app = MCPServer("web-search")
    app.add_tool(ws.web_search, structured_output=True)
    server = uvicorn.Server(
        uvicorn.Config(
            app.streamable_http_app(), host="127.0.0.1", port=port,
            log_level="critical", timeout_graceful_shutdown=1,
        )
    )
    serving = asyncio.create_task(server.serve())

    async def stop():
        server.should_exit = True
        await serving

    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield stop
    finally:
        await stop()


@pytest.mark.real_mcp
def test_http_round_trip_over_loopback(monkeypatch):
    setup(monkeypatch, {"bing": GOOD})

    async def scenario():
        async with asyncio.timeout(10), http_server(monkeypatch):
            manager = mcp_client.MCPClientManager()
            await manager.start_server("web-search")
            try:
                return await manager.call_tool("web-search", "web_search", {"query": "x"})
            finally:
                await manager.shutdown()

    assert asyncio.run(scenario()) == {"results": [EXPECTED]}


@pytest.mark.real_mcp
def test_server_lost_mid_session_only_fails_the_tool_call(monkeypatch):
    async def scenario():
        async with asyncio.timeout(10), http_server(monkeypatch) as stop:
            manager = mcp_client.MCPClientManager()
            await manager.start_server("web-search")  # la tarea "lifespan" conecta
            await stop()

            async def request():
                with pytest.raises(mcp_client.MCPToolError):
                    await manager.call_tool("web-search", "web_search", {"query": "x"})

            await asyncio.create_task(request())
            await asyncio.sleep(0.1)  # la tarea que conectó no debe quedar cancelada
            await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.real_mcp
def test_reconnects_after_server_restart(monkeypatch, capsys):
    setup(monkeypatch, {"bing": GOOD})
    port = free_port()

    async def scenario():
        async with asyncio.timeout(10):
            async with http_server(monkeypatch, port):
                manager = mcp_client.MCPClientManager()  # lee la URL de loopback
                await manager.start_server("web-search")
            async with http_server(monkeypatch, port):  # el contenedor MCP se reinició
                try:
                    return await manager.call_tool("web-search", "web_search", {"query": "x"})
                finally:
                    await manager.shutdown()

    assert asyncio.run(scenario()) == {"results": [EXPECTED]}


@pytest.mark.real_mcp
def test_same_manager_across_event_loops(monkeypatch, capsys):
    """`langgraph-agent ask` corre un asyncio.run por pregunta con el mismo singleton."""
    setup(monkeypatch, {"bing": GOOD})
    port = free_port()
    monkeypatch.setenv("MCP_WEB_SEARCH_URL", f"http://127.0.0.1:{port}/mcp")
    manager = mcp_client.MCPClientManager()

    async def ask():
        async with asyncio.timeout(10), http_server(monkeypatch, port):
            return await manager.call_tool("web-search", "web_search", {"query": "x"})

    assert asyncio.run(ask()) == {"results": [EXPECTED]}
    assert asyncio.run(ask()) == {"results": [EXPECTED]}
    assert "Conexión perdida" not in capsys.readouterr().err


@pytest.mark.real_mcp
def test_unreachable_url_does_not_abort_startup(monkeypatch, capsys):
    monkeypatch.setenv("MCP_WEB_SEARCH_URL", f"http://127.0.0.1:{free_port()}/mcp")

    async def scenario():
        manager = mcp_client.MCPClientManager()
        async with asyncio.timeout(10):
            await manager.start_all()
        await asyncio.sleep(0)  # el event loop debe seguir utilizable
        return manager.connected_servers

    assert asyncio.run(scenario()) == []
    assert "Error al conectar web-search" in capsys.readouterr().err


@pytest.mark.real_mcp
def test_stdio_round_trip_lists_tools(monkeypatch):
    monkeypatch.delenv("MCP_WEB_SEARCH_URL", raising=False)

    async def scenario():
        manager = mcp_client.MCPClientManager()
        async with asyncio.timeout(20):
            await manager.start_server("web-search")
            try:
                return await manager.list_tools("web-search")
            finally:
                await manager.shutdown()

    assert [t["name"] for t in asyncio.run(scenario())] == ["web_search"]
