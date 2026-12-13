"""Configuración de LangFuse sobre OpenTelemetry.

LangFuse se cuelga del tracer provider global que instala `init_tracing()` y
recibe los mismos spans que Tempo, filtrados por `export_to_langfuse`: el span
raíz `agent.run`, los `node.*` y las generations de `langfuse.openai`. Los
spans HTTP de FastAPI quedan solo en Tempo. Sin credenciales no se hace nada.
"""

from __future__ import annotations

import logging

from langfuse import Langfuse
from langfuse._client.span_filter import is_default_export_span
from opentelemetry.sdk.trace import ReadableSpan

from backend.agent.instrumentation import AGENT_SCOPE
from backend.config import settings

logger = logging.getLogger("langfuse")
logger.setLevel(logging.ERROR)

_langfuse: Langfuse | None = None


def export_to_langfuse(span: ReadableSpan) -> bool:
    """Spans que van a LangFuse: los que exporta por defecto más los del agente."""
    return is_default_export_span(span) or (
        span.instrumentation_scope is not None
        and span.instrumentation_scope.name == AGENT_SCOPE
    )


def init_langfuse() -> None:
    """Inicializa LangFuse si hay credenciales. Llamar después de `init_tracing()`."""
    global _langfuse
    if _langfuse is None and settings.langfuse_enabled:
        _langfuse = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url,
            should_export_span=export_to_langfuse,
        )


def init_telemetry() -> None:
    """`init_tracing()` y luego `init_langfuse()`, en ese orden.

    Para los entrypoints fuera de FastAPI (CLI, evals): sin esto, con claves de
    LangFuse las generations quedan huérfanas, sin el span raíz `agent.run`.
    """
    from backend import otel

    otel.init_tracing()
    init_langfuse()


__all__ = ["export_to_langfuse", "init_langfuse", "init_telemetry"]
