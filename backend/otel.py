"""OpenTelemetry setup — tracing distribuido para el LangGraph-Agent.

Exporta trazas a Tempo (o cualquier backend OTLP) y logs a Loki.

Flujo:
    FastAPI request → OTel span → OTLP exporter → Tempo

Para habilitar:
    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
    export OTEL_SERVICE_NAME=langgraph-agent
"""

from __future__ import annotations

import os
import logging

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from backend.config import settings

logger = logging.getLogger("otel")

# Nombre del servicio para identificar trazas en Tempo/Grafana
SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "langgraph-agent")

# Desactivado salvo que se defina (p. ej. http://localhost:4317 para el Tempo de
# docker-compose.monitoring.yml). Antes el default era localhost:4317 y, sin Tempo
# levantado, el backend imprimía errores de exportación en cada request.
OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")


def init_tracing() -> None:
    """Inicializa el tracer provider y el exporter OTLP.

    Esta función debe llamarse una vez al iniciar la app.
    Si no hay endpoint configurado, no hace nada (no traza).
    """
    if not OTLP_ENDPOINT or OTLP_ENDPOINT == "":
        logger.info("[otel] OTLP endpoint no configurado, tracing desactivado")
        return

    resource = Resource.create({
        "service.name": SERVICE_NAME,
        "service.version": "0.2.0",
        "deployment.environment": os.getenv("ENVIRONMENT", "development"),
    })

    provider = TracerProvider(resource=resource)

    try:
        exporter = OTLPSpanExporter(endpoint=OTLP_ENDPOINT)
        processor = BatchSpanProcessor(exporter)
        provider.add_span_processor(processor)
        logger.info(f"[otel] Tracing inicializado → {OTLP_ENDPOINT}")
    except Exception as e:
        logger.warning(f"[otel] No se pudo conectar a {OTLP_ENDPOINT}: {e}")
        # Sin exporter, los spans se descartan silenciosamente

    trace.set_tracer_provider(provider)


def instrument_fastapi(app) -> None:
    """Instrumenta la app FastAPI para tracing automático.

    Agrega spans automáticos para cada request HTTP.
    """
    if not OTLP_ENDPOINT:
        return

    try:
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=trace.get_tracer_provider(),
            excluded_urls="health,metrics",
        )
        logger.info("[otel] FastAPI instrumentado para tracing")
    except Exception as e:
        logger.warning(f"[otel] No se pudo instrumentar FastAPI: {e}")


def get_tracer(name: str = SERVICE_NAME) -> trace.Tracer:
    """Devuelve un tracer para crear spans manuales."""
    return trace.get_tracer(name)
