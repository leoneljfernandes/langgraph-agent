"""MCP Client Manager.

Maneja el ciclo de vida de conexiones a servidores MCP (stdio o streamable HTTP).
Los servidores se definen en _default_servers() y se conectan bajo demanda.
Si el transporte se cae, call_tool reconecta una vez y reintenta.
"""

from __future__ import annotations

import os
import sys
import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import anyio
from mcp import StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, INVALID_REQUEST

from backend.metrics import MCP_TOOL_CALLS, MCP_TOOL_DURATION

# Tope por llamada: una búsqueda colgada no puede frenar el grafo. Al vencer, el SDK
# lanza MCPError(REQUEST_TIMEOUT), que se reporta como MCPToolError sin reintentar.
TOOL_TIMEOUT_SECONDS = 30.0
# Tope para cerrar una conexión muerta antes de reemplazarla.
_CLOSE_TIMEOUT_SECONDS = 5.0

_TRANSPORT_ERRORS = (
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    ConnectionError,
    OSError,
    EOFError,
)
# HTTP 404 con id de sesión: el servidor se reinició y olvidó la sesión; según la spec
# MCP el cliente debe abrir una nueva. El SDK lo entrega como INVALID_REQUEST, código
# que comparte con peticiones mal formadas, así que se distingue por el mensaje.
_SESSION_LOST_MESSAGES = ("Session not found", "Session terminated")


class MCPToolError(Exception):
    """La herramienta MCP no pudo devolver un resultado estructurado."""


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _is_transport_error(e: BaseException) -> bool:
    """Errores que indican conexión rota (no un fallo de la herramienta).

    Con mcp 2.3 un transporte caído suele llegar como MCPError(CONNECTION_CLOSED) y una
    sesión olvidada como MCPError(INVALID_REQUEST, "Session not found"); los demás
    MCPError (timeout, parámetros inválidos…) son errores de la llamada.
    """
    if isinstance(e, MCPError):
        return e.code == CONNECTION_CLOSED or (
            e.code == INVALID_REQUEST and e.message in _SESSION_LOST_MESSAGES
        )
    return isinstance(e, _TRANSPORT_ERRORS)


@dataclass
class MCPServerDef:
    """Definición de un servidor MCP."""

    name: str
    module_path: str  # backend.mcp.servers.web_search
    enabled: bool = True
    url: str | None = None  # si está, se conecta por HTTP en vez de lanzar el subproceso


# ── Config de servidores ────────────────────────────────────
def _default_servers() -> list[MCPServerDef]:
    """Se evalúa al crear el manager, cuando .env ya está cargado."""
    return [
        MCPServerDef(
            name="web-search",
            module_path="backend.mcp.servers.web_search",
            url=os.getenv("MCP_WEB_SEARCH_URL") or None,
        ),
    ]


def _server_params(module_path: str) -> StdioServerParameters:
    """Crea StdioServerParameters para lanzar un MCP server como subproceso."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", module_path],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [os.getcwd(), os.environ.get("PYTHONPATH", "")]
            ),
        },
    )


class _MCPConnection:
    """Mantiene una conexión activa a un servidor MCP.

    Los contextos viven en una tarea propia: si el transporte HTTP se cae, cancela
    la tarea que lo abrió, y esa no puede ser el lifespan ni un request.
    La conexión pertenece al event loop donde se abrió: la CLI hace un asyncio.run por
    pregunta, y desde otro loop la conexión cuenta como muerta.
    """

    def __init__(self) -> None:
        self.session: ClientSession | None = None
        self._closing = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def alive(self) -> bool:
        """Hay sesión, la tarea del transporte sigue corriendo y es del loop actual."""
        return (
            self.session is not None
            and self._task is not None
            and not self._task.done()
            and self._loop is _running_loop()
        )

    async def connect(self, target: StdioServerParameters | str) -> None:
        """Conecta al servidor (subproceso o URL) y mantiene los contextos abiertos."""
        self._loop = asyncio.get_running_loop()
        ready: asyncio.Future[None] = self._loop.create_future()
        self._task = asyncio.create_task(self._run(target, ready))
        try:
            await ready
        except BaseException:
            self._task.cancel()
            raise

    async def _run(
        self, target: StdioServerParameters | str, ready: asyncio.Future[None]
    ) -> None:
        transport = (
            streamable_http_client(target) if isinstance(target, str) else stdio_client(target)
        )
        try:
            async with transport as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                self.session = session
                ready.set_result(None)
                await self._closing.wait()
        except BaseException as e:  # incluye la cancelación que dispara el transporte
            if not ready.done():
                ready.set_exception(ConnectionError(f"No se pudo conectar: {e!r}"))
            elif not isinstance(e, asyncio.CancelledError) and not self._closing.is_set():
                # La cancelación viene de afuera (connect() cancelado, cierre del loop al
                # terminar un asyncio.run): no es una pérdida. Una caída real del transporte
                # además se reporta en la próxima llamada, al reconectar.
                print(f"[mcp] Conexión perdida: {e!r}", file=sys.stderr)
        finally:
            self.session = None

    async def close(self) -> None:
        """Cierra la conexión limpiamente; si el transporte no responde, cancela la tarea."""
        if self._loop is not _running_loop():
            # Tarea de otro loop: no se puede esperar desde acá. Si ese loop ya cerró,
            # asyncio.run la canceló al terminar; si sigue vivo, se le pide el cierre.
            if self._loop is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._closing.set)
            self.session = None
            return
        self._closing.set()
        if self._task is not None:
            _, pending = await asyncio.wait([self._task], timeout=_CLOSE_TIMEOUT_SECONDS)
            if pending:
                self._task.cancel()
                await asyncio.wait([self._task])
        self.session = None


async def _connect_server(server: MCPServerDef) -> _MCPConnection:
    """Fábrica por defecto: subproceso stdio, o streamable HTTP si el servidor tiene URL."""
    conn = _MCPConnection()
    await conn.connect(server.url or _server_params(server.module_path))
    return conn


class MCPClientManager:
    """Mantiene conexiones activas a servidores MCP y las rehace si se caen."""

    def __init__(
        self,
        servers: list[MCPServerDef] | None = None,
        connection_factory: Callable[[MCPServerDef], Awaitable[_MCPConnection]] | None = None,
    ) -> None:
        self._servers = servers or _default_servers()
        self._connection_factory = connection_factory or _connect_server
        self._connections: dict[str, _MCPConnection] = {}
        # Un lock por servidor: dos llamadas que ven la caída a la vez reconectan una sola vez.
        # Se guarda con su loop: un asyncio.Lock disputado queda atado al loop donde se usó.
        self._locks: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}

    def _lock(self, name: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        entry = self._locks.get(name)
        if entry is None or entry[0] is not loop:
            entry = self._locks[name] = (loop, asyncio.Lock())
        return entry[1]

    def _server(self, name: str) -> MCPServerDef | None:
        return next((s for s in self._servers if s.name == name), None)

    async def start_server(self, name: str) -> None:
        """Inicia y conecta un servidor MCP por nombre."""
        server = self._server(name)
        if server is None:
            raise ValueError(f"Servidor MCP desconocido: {name}")
        if not server.enabled:
            return

        # Cerrar conexión previa si existe
        old = self._connections.pop(name, None)
        if old is not None:
            await old.close()

        self._connections[name] = await self._connection_factory(server)

    async def start_all(self) -> None:
        """Inicia todos los servidores MCP habilitados."""
        for server in self._servers:
            if server.enabled:
                try:
                    await self.start_server(server.name)
                except Exception as e:
                    print(
                        f"[mcp] Error al conectar {server.name}: {e}",
                        file=sys.stderr,
                    )

    async def _live_connection(
        self, name: str, stale: _MCPConnection | None = None
    ) -> _MCPConnection:
        """Devuelve una conexión viva, conectando si hace falta.

        `stale` es la conexión con la que la llamada acaba de fallar: no se reutiliza,
        salvo que otra llamada ya la haya reemplazado mientras se esperaba el lock.
        Lanza MCPToolError si el servidor no existe o no se puede conectar.
        """
        server = self._server(name)
        if server is None or not server.enabled:
            raise MCPToolError(f"Servidor MCP '{name}' no conectado.")

        async with self._lock(name):
            conn = self._connections.get(name)
            if conn is not None and conn is not stale and conn.alive:
                return conn
            if conn is not None:
                del self._connections[name]
                try:
                    await conn.close()
                except Exception as e:  # una conexión muerta que no cierra no impide reconectar
                    print(f"[mcp] {name}: error al cerrar la conexión vieja: {e!r}", file=sys.stderr)
            try:
                conn = await self._connection_factory(server)
            except Exception as e:
                raise MCPToolError(f"Servidor MCP '{name}' no conectado: {e}") from e
            self._connections[name] = conn
            return conn

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict | None = None,
    ) -> dict:
        """Llama a una herramienta MCP y devuelve su contenido estructurado.

        Si no hay sesión viva, conecta. Si la llamada falla por el transporte, reconecta
        una vez y reintenta. Lanza MCPToolError si el servidor no se puede conectar,
        la llamada falla o la respuesta no trae contenido estructurado.
        """
        target = f"{server_name}/{tool_name}"
        start = time.perf_counter()
        # "failed": no se pudo conectar o el transporte falló. "tool_error": la llamada
        # llegó y falló. None: cancelada, no se cuenta.
        status: str | None = "failed"
        try:
            conn = await self._live_connection(server_name)
            reconnected = False
            try:
                result = await self._invoke(conn, tool_name, arguments)
            except Exception as e:
                if not _is_transport_error(e):
                    status = "tool_error"
                    raise MCPToolError(f"Error al llamar a {target}: {e}") from e
                print(f"[mcp] {server_name}: transporte caído ({e!r}), reconectando", file=sys.stderr)
                conn = await self._live_connection(server_name, stale=conn)
                reconnected = True
                try:
                    result = await self._invoke(conn, tool_name, arguments)
                except Exception as e:
                    if not _is_transport_error(e):
                        status = "tool_error"
                    raise MCPToolError(f"Error al llamar a {target}: {e}") from e

            if result.is_error:
                status = "tool_error"
                detail = " ".join(getattr(item, "text", "") for item in result.content)
                raise MCPToolError(f"{target} devolvió un error: {detail}")
            if result.structured_content is None:
                status = "tool_error"
                raise MCPToolError(f"{target} respondió sin contenido estructurado.")
            status = "reconnected" if reconnected else "ok"
            return result.structured_content
        except asyncio.CancelledError:
            status = None
            raise
        finally:
            if status is not None:
                MCP_TOOL_CALLS.labels(tool=tool_name, status=status).inc()
                MCP_TOOL_DURATION.labels(tool=tool_name).observe(time.perf_counter() - start)

    @staticmethod
    async def _invoke(conn: _MCPConnection, tool_name: str, arguments: dict | None):
        session = conn.session
        if session is None:  # la conexión murió entre que se obtuvo y se usó
            raise ConnectionError("sesión MCP cerrada")
        return await session.call_tool(
            tool_name, arguments or {}, read_timeout_seconds=TOOL_TIMEOUT_SECONDS
        )

    async def list_tools(self, server_name: str) -> list[dict]:
        """Lista las herramientas disponibles en un servidor."""
        conn = self._connections.get(server_name)
        if conn is None or not conn.alive:
            return []

        tools = await conn.session.list_tools()
        return [
            {"name": t.name, "description": t.description}
            for t in tools.tools
        ]

    async def shutdown(self) -> None:
        """Cierra todas las conexiones."""
        for name in list(self._connections.keys()):
            conn = self._connections.pop(name, None)
            if conn is not None:
                await conn.close()

    @property
    def connected_servers(self) -> list[str]:
        return [name for name, conn in self._connections.items() if conn.alive]


# ── Singleton global ────────────────────────────────────────
_client_manager: MCPClientManager | None = None


def get_mcp_client() -> MCPClientManager:
    """Devuelve el singleton del MCP client manager."""
    global _client_manager
    if _client_manager is None:
        _client_manager = MCPClientManager()
    return _client_manager


async def init_mcp() -> None:
    """Inicializa todas las conexiones MCP (llamar al startup)."""
    client = get_mcp_client()
    await client.start_all()


async def shutdown_mcp() -> None:
    """Cierra todas las conexiones MCP (llamar al shutdown)."""
    client = get_mcp_client()
    await client.shutdown()
