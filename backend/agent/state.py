"""Estado del agente LangGraph.

Cada nodo del grafo lee y escribe en este estado compartido.
"""

from __future__ import annotations

from typing import TypedDict, Literal, Any

Route = Literal["rag", "web", "both"]


class AgentState(TypedDict):
    """Estado mutable que fluye a través del grafo."""

    # Input
    question: str
    session_id: str | None  # Para memoria de conversación

    # Guardrails
    guard_blocked: bool  # True si el input guard bloqueó la pregunta
    guard_reason: str | None  # Por qué se bloqueó
    guard_verdict: str | None  # "pass" | "blocked_topic" | "blocked_injection"

    # Router
    route: Route | None  # Clasificación de la pregunta
    route_reason: str | None  # Por qué se eligió esa ruta

    # Retrieval
    retrieved_chunks: list[dict]  # Resultados de pgvector
    web_results: list[dict]  # Resultados web

    # Contexto ensamblado
    context: str  # Texto del contexto para el LLM
    conversation_history: list[dict]  # Mensajes anteriores

    # Output
    response: str  # Respuesta final
    citations: list[dict]  # Citas formateadas
    hallucination_warning: str | None  # Advertencia si se detectó posible alucinación

    # Tracing
    trace_id: str | None


def initial_state(
    question: str,
    session_id: str | None,
    history: list[dict],
    trace_id: str | None = None,
) -> AgentState:
    """Estado de entrada del grafo. Único lugar donde se arma."""
    return {
        "question": question,
        "session_id": session_id,
        "guard_blocked": False,
        "guard_reason": None,
        "guard_verdict": None,
        "route": None,
        "route_reason": None,
        "retrieved_chunks": [],
        "web_results": [],
        "context": "",
        "conversation_history": history,
        "response": "",
        "citations": [],
        "hallucination_warning": None,
        "trace_id": trace_id,
    }
