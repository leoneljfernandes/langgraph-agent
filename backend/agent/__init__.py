"""Agente LangGraph: orquestación del pipeline RAG + routing + memoria."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from backend.agent.graph import agent
from backend.agent.instrumentation import (
    agent_run_span,
    current_trace_id,
    log_run_finished,
    set_run_output,
)
from backend.agent.state import initial_state
from backend.memory import load_history, save_exchange
from backend.metrics import record_agent_run

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    answer: str
    citations: list[dict] = field(default_factory=list)
    route: str = "rag"
    route_reason: str = ""
    chunks_count: int = 0
    # Textos en los que se apoyó la respuesta, en el orden de las citas (evals).
    contexts: list[str] = field(default_factory=list)
    hallucination_warning: str | None = None
    trace_id: str | None = None


def _build_contexts(chunks: list[dict], web_results: list[dict]) -> list[str]:
    """Mismo orden que `build_citations`: primero la documentación, luego la web."""
    return [c["content"] for c in chunks] + [
        f"{r.get('title', 'Sin título')}\n{r.get('snippet', '')}" for r in web_results
    ]


async def ask(question: str, session_id: str | None = None) -> AgentResult:
    """Ejecuta el agente LangGraph completo, dentro del span raíz `agent.run`.

    1. Carga historial de la sesión (si existe)
    2. Ejecuta el grafo con el estado inicial
    3. Guarda el exchange en la base
    """
    started = time.perf_counter()
    with agent_run_span("ask", session_id, question) as span:
        trace_id = current_trace_id()
        # 1. Cargar historial
        history = []
        if session_id:
            history = await load_history(session_id)

        # 2. Ejecutar el grafo
        result = await agent.ainvoke(
            initial_state(question, session_id, history, trace_id=trace_id)
        )
        response = result.get("response", "")
        set_run_output(span, response)
        record_agent_run(result, "ask")

        # 3. Guardar en memoria
        if session_id:
            await save_exchange(
                session_id,
                question,
                response,
                metadata={"route": result.get("route")},
            )

        log_run_finished(logger, result.get("route"), session_id, started)

    return AgentResult(
        answer=response,
        citations=result.get("citations", []),
        route=result.get("route", "rag"),
        route_reason=result.get("route_reason", ""),
        chunks_count=len(result.get("retrieved_chunks", [])),
        contexts=_build_contexts(
            result.get("retrieved_chunks", []), result.get("web_results", [])
        ),
        hallucination_warning=result.get("hallucination_warning"),
        trace_id=trace_id,
    )
