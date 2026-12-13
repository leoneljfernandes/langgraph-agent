"""Cliente MCP: reconexión, errores de herramienta y vida de la conexión (sin red)."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import anyio
import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, INVALID_PARAMS, INVALID_REQUEST, REQUEST_TIMEOUT

from backend.mcp import client as mcp_client

SERVER = mcp_client.MCPServerDef(name="web-search", module_path="unused")


class FakeConnection:
    """Conexión viva con una sesión cuyo call_tool es `call_tool`."""

    def __init__(self, call_tool) -> None:
        self.session = SimpleNamespace(call_tool=call_tool)
        self.alive = True
        self.closed = False

    async def close(self) -> None:
        self.closed = True
        self.alive = False
        self.session = None


class Factory:
    """Fábrica de conexiones: cada llamada consume un comportamiento (el último se repite).

    Un comportamiento es una excepción (la conexión falla) o un call_tool falso.
    """

    def __init__(self, *behaviours) -> None:
        self.behaviours = list(behaviours)
        self.calls = 0
        self.connections: list[FakeConnection] = []

    async def __call__(self, server: mcp_client.MCPServerDef) -> FakeConnection:
        self.calls += 1
        await asyncio.sleep(0)  # conectar cede el control, como una conexión real
        behaviour = self.behaviours.pop(0) if len(self.behaviours) > 1 else self.behaviours[0]
        if isinstance(behaviour, BaseException):
            raise behaviour
        conn = FakeConnection(behaviour)
        self.connections.append(conn)
        return conn


def result(structured=None, is_error=False, text=""):
    return SimpleNamespace(
        structured_content=structured, is_error=is_error, content=[SimpleNamespace(text=text)]
    )


def returning(res):
    async def call_tool(name, arguments, **kwargs):
        return res

    return call_tool


def ok(structured=None):
    return returning(result({"results": []} if structured is None else structured))


def raising(exc):
    async def call_tool(name, arguments, **kwargs):
        await asyncio.sleep(0)  # deja correr a las llamadas concurrentes antes de fallar
        raise exc

    return call_tool


def manager_with(factory) -> mcp_client.MCPClientManager:
    return mcp_client.MCPClientManager(servers=[SERVER], connection_factory=factory)


async def started(factory) -> mcp_client.MCPClientManager:
    manager = manager_with(factory)
    await manager.start_all()
    return manager


async def call(manager):
    return await manager.call_tool("web-search", "web_search", {"query": "x"})


def run(scenario):
    return asyncio.run(scenario())


# ── Resultado de la herramienta ─────────────────────────────


def test_returns_structured_content():
    async def scenario():
        return await call(await started(Factory(ok({"results": [1]}))))

    assert run(scenario) == {"results": [1]}


def test_passes_read_timeout_to_session():
    seen = {}

    async def call_tool(name, arguments, **kwargs):
        seen.update(kwargs)
        return result({"results": []})

    async def scenario():
        await call(await started(Factory(call_tool)))

    run(scenario)
    assert seen["read_timeout_seconds"] == mcp_client.TOOL_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "fake, message",
    [
        (result({"results": []}, is_error=True, text="motor roto"), "motor roto"),
        (result(None), "sin contenido estructurado"),
    ],
)
def test_raises_on_bad_result(fake, message):
    async def scenario():
        await call(await started(Factory(returning(fake))))

    with pytest.raises(mcp_client.MCPToolError, match=message):
        run(scenario)


# ── Reconexión ──────────────────────────────────────────────


def test_reconnects_once_after_dead_session():
    factory = Factory(raising(anyio.ClosedResourceError()), ok())

    async def scenario():
        return await call(await started(factory))

    assert run(scenario) == {"results": []}
    assert factory.calls == 2
    assert factory.connections[0].closed  # la conexión muerta se cierra al reemplazarla


@pytest.mark.parametrize(
    "exc",
    [
        anyio.BrokenResourceError(),
        ConnectionError("pipe cerrado"),
        OSError("reset"),
        EOFError(),
        MCPError(code=CONNECTION_CLOSED, message="Connection closed"),
        # el servidor se reinició y no conoce el id de sesión (HTTP 404)
        MCPError(code=INVALID_REQUEST, message="Session not found"),
        MCPError(code=INVALID_REQUEST, message="Session terminated"),
    ],
)
def test_transport_errors_reconnect(exc):
    factory = Factory(raising(exc), ok())

    async def scenario():
        return await call(await started(factory))

    assert run(scenario) == {"results": []}
    assert factory.calls == 2


def test_gives_up_after_second_failure():
    factory = Factory(raising(ConnectionError("pipe cerrado")))

    async def scenario():
        await call(await started(factory))

    with pytest.raises(mcp_client.MCPToolError, match="pipe cerrado"):
        run(scenario)
    assert factory.calls == 2


def test_tool_error_does_not_reconnect():
    factory = Factory(returning(result({"results": []}, is_error=True, text="motor roto")))

    async def scenario():
        await call(await started(factory))

    with pytest.raises(mcp_client.MCPToolError, match="motor roto"):
        run(scenario)
    assert factory.calls == 1


@pytest.mark.parametrize(
    "exc",
    [
        MCPError(code=REQUEST_TIMEOUT, message="Request 'tools/call' timed out"),
        MCPError(code=INVALID_PARAMS, message="argumentos inválidos"),
        MCPError(code=INVALID_REQUEST, message="petición inválida"),
        ValueError("respuesta rara"),
    ],
)
def test_non_transport_errors_do_not_reconnect(exc):
    factory = Factory(raising(exc), ok())

    async def scenario():
        await call(await started(factory))

    with pytest.raises(mcp_client.MCPToolError):
        run(scenario)
    assert factory.calls == 1


def test_connects_lazily_if_startup_failed():
    factory = Factory(ConnectionError("no levanta"), ok())

    async def scenario():
        manager = await started(factory)
        assert manager.connected_servers == []
        return await call(manager), manager.connected_servers

    assert run(scenario) == ({"results": []}, ["web-search"])
    assert factory.calls == 2


def test_raises_when_server_cannot_connect():
    factory = Factory(ConnectionError("no levanta"))

    async def scenario():
        await call(manager_with(factory))

    with pytest.raises(mcp_client.MCPToolError, match="no conectado"):
        run(scenario)
    assert factory.calls == 1


def test_dead_connection_reconnects_before_calling():
    factory = Factory(ok({"results": ["vieja"]}), ok({"results": ["nueva"]}))

    async def scenario():
        manager = await started(factory)
        factory.connections[0].alive = False  # el transporte se cayó sin que nadie llamara
        assert manager.connected_servers == []
        return await call(manager)

    assert run(scenario) == {"results": ["nueva"]}
    assert factory.calls == 2


def test_concurrent_calls_reconnect_once():
    factory = Factory(raising(anyio.ClosedResourceError()), ok())

    async def scenario():
        manager = await started(factory)
        return await asyncio.gather(call(manager), call(manager))

    assert run(scenario) == [{"results": []}, {"results": []}]
    assert factory.calls == 2


def test_lock_works_across_event_loops():
    """La CLI hace un asyncio.run por pregunta sobre el mismo manager (singleton)."""
    factory = Factory(raising(anyio.ClosedResourceError()), ok())
    manager = manager_with(factory)

    async def concurrent_calls():
        return await asyncio.gather(call(manager), call(manager))

    async def first():
        await manager.start_all()
        return await concurrent_calls()  # el lock queda disputado en este loop

    async def second():
        factory.connections[-1].alive = False  # la conexión del loop anterior ya no sirve
        return await concurrent_calls()

    assert asyncio.run(first()) == [{"results": []}] * 2
    assert asyncio.run(second()) == [{"results": []}] * 2
    assert factory.calls == 3


def test_reconnect_survives_failing_close():
    factory = Factory(raising(anyio.ClosedResourceError()), ok())

    async def scenario():
        manager = await started(factory)

        async def broken_close():
            raise RuntimeError("Event loop is closed")

        factory.connections[0].close = broken_close
        return await call(manager)

    assert run(scenario) == {"results": []}


def test_default_server_is_blocked_in_tests():
    """Guarda de conftest: sin el marker real_mcp no se lanza el servidor real."""

    async def scenario():
        await mcp_client.get_mcp_client().call_tool("web-search", "web_search", {"query": "x"})

    with pytest.raises(mcp_client.MCPToolError, match="bloqueada"):
        run(scenario)


def test_unknown_server_raises_tool_error():
    async def scenario():
        await manager_with(Factory(ok())).call_tool("otro", "web_search", {})

    with pytest.raises(mcp_client.MCPToolError, match="no conectado"):
        run(scenario)


# ── _MCPConnection ──────────────────────────────────────────


def test_cancel_during_startup_is_silent(monkeypatch, capsys):
    @contextlib.asynccontextmanager
    async def hanging_transport(url):
        await asyncio.Event().wait()  # el servidor nunca responde
        yield None, None

    monkeypatch.setattr(mcp_client, "streamable_http_client", hanging_transport)

    async def scenario():
        conn = mcp_client._MCPConnection()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await conn.connect("http://127.0.0.1:1/mcp")
        await asyncio.sleep(0.05)  # deja terminar la tarea cancelada
        assert not conn.alive

    run(scenario)
    assert "Conexión perdida" not in capsys.readouterr().err


def test_close_cancels_transport_that_does_not_finish(monkeypatch):
    monkeypatch.setattr(mcp_client, "_CLOSE_TIMEOUT_SECONDS", 0.01)

    async def scenario():
        conn = mcp_client._MCPConnection()
        conn._loop = asyncio.get_running_loop()
        conn._task = asyncio.create_task(asyncio.Event().wait())  # transporte colgado al cerrar
        async with asyncio.timeout(1):
            await conn.close()
        return conn._task.cancelled()

    assert run(scenario)
