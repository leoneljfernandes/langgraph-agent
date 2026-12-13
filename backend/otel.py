"""OpenTelemetry setup — tracing distribuido para el LangGraph-Agent.

Exporta trazas a Tempo (o cualquier backend OTLP) y logs a Loki.

Flujo:
    FastAPI request → OTel span → OTLP exporter → Tempo

Para habilitar:
    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
    export OTEL_SERVICE_NAME=langgraph-agent

Con claves de LangFuse también se instala el provider global (sin exporter
OTLP si no hay endpoint): LangFuse le agrega su propio procesador.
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


def _tracing_wanted(otlp_endpoint: str, langfuse_enabled: bool) -> tuple[bool, bool]:
    """Decide `(instalar_provider, agregar_exporter_otlp)`.

    El provider global hace falta si hay a dónde mandar spans: Tempo (OTLP) o
    LangFuse, que se cuelga de ese mismo provider. El exporter OTLP solo se
    agrega si hay endpoint; así los spans de los nodos llegan a LangFuse
    aunque Tempo esté apagado.
    """
    return bool(otlp_endpoint or langfuse_enabled), bool(otlp_endpoint)


def init_tracing() -> None:
    """Instala el tracer provider global y, si hay endpoint, el exporter OTLP.

    Debe llamarse una vez al iniciar la app, antes de `init_langfuse()`.
    Sin OTLP ni LangFuse no hace nada.
    """
    install, add_otlp = _tracing_wanted(OTLP_ENDPOINT, settings.langfuse_enabled)
    if not install:
        logger.info("[otel] Sin OTLP ni LangFuse configurados, tracing desactivado")
        return

    resource = Resource.create({
        "service.name": SERVICE_NAME,
        "service.version": "0.2.0",
        "deployment.environment": os.getenv("ENVIRONMENT", "development"),
    })

    provider = TracerProvider(resource=resource)

    if add_otlp:
        try:
            exporter = OTLPSpanExporter(endpoint=OTLP_ENDPOINT)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info(f"[otel] Tracing inicializado → {OTLP_ENDPOINT}")
        except Exception as e:
            logger.warning(f"[otel] No se pudo conectar a {OTLP_ENDPOINT}: {e}")
            # Sin exporter OTLP, los spans solo van a LangFuse (si está activo)
    else:
        logger.info("[otel] Sin OTLP: el provider solo alimenta a LangFuse")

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
