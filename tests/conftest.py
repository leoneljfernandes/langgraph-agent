"""Fixtures comunes de los tests."""

from __future__ import annotations

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from backend import otel
from backend.config import settings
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


@pytest.fixture(autouse=True)
def _no_real_telemetry(monkeypatch):
    """Ningún test manda trazas por la red, aunque exista un .env con claves.

    Sin claves de LangFuse, `backend.llm` no importa `langfuse.openai` y
    `init_tracing` no agrega el exporter OTLP.
    """
    for var in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    monkeypatch.setattr(settings, "langfuse_secret_key", "")
    monkeypatch.setattr(otel, "OTLP_ENDPOINT", "")


@pytest.fixture(autouse=True)
def _annotate_guard_mode(monkeypatch):
    """La suite no depende de OUTPUT_GUARD_MODE del .env; quien pruebe verify lo fija."""
    monkeypatch.setattr(settings, "output_guard_mode", "annotate")


@pytest.fixture(scope="session")
def _span_exporter() -> InMemorySpanExporter:
    """Exporter en memoria colgado del provider global, una vez por sesión.

    El provider global de OTel solo se fija una vez por proceso: si ya hay uno
    del SDK, se le agrega el procesador en vez de reemplazarlo.
    """
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def spans(_span_exporter: InMemorySpanExporter):
    """Spans terminados durante el test (se limpian antes y después)."""
    _span_exporter.clear()
    yield _span_exporter
    _span_exporter.clear()
