"""MCP Client Manager.

Maneja el ciclo de vida de conexiones a servidores MCP via stdio.
Los servidores se definen en MCP_SERVER_CONFIG y se conectan bajo demanda.
"""

from __future__ import annotations

import os
import sys
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.session import ClientSession


class MCPToolError(Exception):
    """La herramienta MCP no pudo devolver un resultado estructurado."""


@dataclass
class MCPServerDef:
    """Definición de un servidor MCP."""

    name: str
    module_path: str  # backend.mcp.servers.web_search
    enabled: bool = True


# ── Config de servidores ────────────────────────────────────
MCP_SERVER_CONFIG: list[MCPServerDef] = [
    MCPServerDef(
        name="web-search",
        module_path="backend.mcp.servers.web_search",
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
    """Mantiene una conexión activa a un servidor MCP."""

    def __init__(self) -> None:
        self.stack = AsyncExitStack()
        self.session: ClientSession | None = None

    async def connect(self, params: StdioServerParameters) -> None:
        """Conecta al servidor y mantiene los contextos abiertos."""
        streams = await self.stack.enter_async_context(stdio_client(params))
        read, write = streams
        session = await self.stack.enter_async_context(
            ClientSession(read, write)
        )
        await session.initialize()
        self.session = session

    async def close(self) -> None:
        """Cierra la conexión limpiamente."""
        try:
            await self.stack.aclose()
        except Exception:
            pass
        self.session = None


class MCPClientManager:
    """Mantiene conexiones activas a servidores MCP."""

    def __init__(self, servers: list[MCPServerDef] | None = None) -> None:
        self._servers = servers or MCP_SERVER_CONFIG
        self._connections: dict[str, _MCPConnection] = {}

    async def start_server(self, name: str) -> None:
        """Inicia y conecta un servidor MCP por nombre."""
        server = next((s for s in self._servers if s.name == name), None)
        if server is None:
            raise ValueError(f"Servidor MCP desconocido: {name}")
        if not server.enabled:
            return

        # Cerrar conexión previa si existe
        old = self._connections.pop(name, None)
        if old is not None:
            await old.close()

        params = _server_params(server.module_path)
        conn = _MCPConnection()
        await conn.connect(params)
        self._connections[name] = conn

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

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict | None = None,
    ) -> dict:
        """Llama a una herramienta MCP y devuelve su contenido estructurado.

        Lanza MCPToolError si el servidor no está conectado, la llamada falla
        o la respuesta no trae contenido estructurado.
        """
        conn = self._connections.get(server_name)
        if conn is None or conn.session is None:
            raise MCPToolError(f"Servidor MCP '{server_name}' no conectado.")

        target = f"{server_name}/{tool_name}"
        try:
            result = await conn.session.call_tool(tool_name, arguments or {})
        except Exception as e:
            raise MCPToolError(f"Error al llamar a {target}: {e}") from e

        if result.is_error:
            detail = " ".join(getattr(item, "text", "") for item in result.content)
            raise MCPToolError(f"{target} devolvió un error: {detail}")
        if result.structured_content is None:
            raise MCPToolError(f"{target} respondió sin contenido estructurado.")
        return result.structured_content

    async def list_tools(self, server_name: str) -> list[dict]:
        """Lista las herramientas disponibles en un servidor."""
        conn = self._connections.get(server_name)
        if conn is None or conn.session is None:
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
        return list(self._connections.keys())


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
