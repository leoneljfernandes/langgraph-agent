"""Spans de OpenTelemetry del agente (uno raíz por corrida y uno por nodo) y
latencia de cada nodo en Prometheus.

Los spans salen del tracer `AGENT_SCOPE`. El filtro de `backend.tracing` deja
pasar ese scope a LangFuse; Tempo recibe todo lo del provider global. Así una
misma traza (mismo `trace_id`) se ve en los dos.
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Literal

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from backend.agent.state import AgentState
from backend.config import settings
from backend.metrics import AGENT_NODE_DURATION

AGENT_SCOPE = "langgraph-agent.agent"

# Atributo de conteo por nodo: (atributo del span, clave de la salida del nodo)
_COUNT_ATTRIBUTES = {
    "rag_tool": ("rag.chunks", "retrieved_chunks"),
    "web_search": ("web.results", "web_results"),
}


def _tracer() -> trace.Tracer:
    # Se resuelve en cada llamada: el provider global puede instalarse después
    # de importar este módulo (lifespan de FastAPI, fixture de tests).
    return trace.get_tracer(AGENT_SCOPE)


def instrument_node(
    name: str, fn: Callable[[AgentState], Awaitable[dict]]
) -> Callable[[AgentState], Awaitable[dict]]:
    """Envuelve un nodo del grafo en el span `node.<name>` y mide su duración."""

    @functools.wraps(fn)
    async def wrapper(state: AgentState) -> dict:
        with _tracer().start_as_current_span(
            f"node.{name}",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("agent.node", name)
            try:
                # También cuenta la duración de los nodos que fallan
                with AGENT_NODE_DURATION.labels(node=name).time():
                    output = await fn(state)
            except Exception as exc:
                # La cancelación (BaseException) no se marca como error del nodo
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            _set_output_attributes(span, name, output)
            return output

    return wrapper


def _set_output_attributes(span: Span, name: str, output: dict) -> None:
    if not isinstance(output, dict):
        return
    if output.get("route"):
        span.set_attribute("agent.route", output["route"])
    if name in _COUNT_ATTRIBUTES:
        attribute, key = _COUNT_ATTRIBUTES[name]
        if key in output:
            span.set_attribute(attribute, len(output[key] or []))


@contextmanager
def agent_run_span(
    entrypoint: Literal["ask", "stream"],
    session_id: str | None,
    question: str,
) -> Iterator[Span]:
    """Span raíz `agent.run` de una corrida del agente.

    Los atributos `langfuse.trace.*` y `session.id` le dan nombre, sesión e
    input a la traza en LangFuse. La salida se escribe con `set_run_output`.
    El texto de la pregunta solo se agrega con LangFuse activo: sin LangFuse
    no tiene destino y no debe viajar a Tempo.
    """
    attributes = {
        "langfuse.trace.name": "agent_pipeline",
        "agent.entrypoint": entrypoint,
    }
    if settings.langfuse_enabled:
        attributes["langfuse.trace.input"] = question
        attributes["langfuse.observation.input"] = question
    if session_id:
        attributes["session.id"] = session_id
    with _tracer().start_as_current_span("agent.run", attributes=attributes) as span:
        yield span


def set_run_output(span: Span, response: str) -> None:
    """Escribe la respuesta final sobre el span raíz (solo con LangFuse activo)."""
    if not settings.langfuse_enabled:
        return
    span.set_attribute("langfuse.trace.output", response)
    span.set_attribute("langfuse.observation.output", response)


def log_run_finished(
    logger: logging.Logger, route: str | None, session_id: str | None, started: float
) -> None:
    """Línea de cierre de una corrida, la que alimenta el dashboard de logs.

    `started` es el `time.perf_counter()` del comienzo. Se llama dentro del
    span raíz para que la línea lleve su `trace_id`.
    """
    logger.info(
        "agent run finished",
        extra={
            "route": route,
            "session_id": session_id,
            "duration_ms": round((time.perf_counter() - started) * 1000),
        },
    )


def current_trace_id() -> str | None:
    """`trace_id` del span activo en hex de 32 caracteres, o `None` si no hay."""
    context = trace.get_current_span().get_span_context()
    if not context.is_valid:
        return None
    return format(context.trace_id, "032x")
