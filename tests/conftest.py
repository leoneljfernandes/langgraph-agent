"""Fixtures comunes de los tests."""

from __future__ import annotations

import pytest

from backend.mcp import client as mcp_client


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_mcp: el test conecta de verdad con un servidor MCP (loopback o subproceso stdio)",
    )


@pytest.fixture(autouse=True)
def _no_real_mcp_server(request, monkeypatch):
    """Ningún test llega al servidor MCP real (búsqueda web en internet) sin pedirlo.

    Sin el marker `real_mcp`, la fábrica de conexiones por defecto falla; con el marker,
    el test conecta de verdad y es responsable de apuntar a loopback o de no buscar.
    """
    # Nunca el servidor de .env / docker, ni un singleton heredado de otro test
    monkeypatch.delenv("MCP_WEB_SEARCH_URL", raising=False)
    monkeypatch.setattr(mcp_client, "_client_manager", None)
    if request.node.get_closest_marker("real_mcp"):
        return

    async def blocked(server):
        raise ConnectionError(
            f"tests: conexión real a '{server.name}' bloqueada (usar @pytest.mark.real_mcp)"
        )

    monkeypatch.setattr(mcp_client, "_connect_server", blocked)
