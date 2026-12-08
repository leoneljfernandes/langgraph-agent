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

    # Router
    route: Route | None  # Clasificación de la pregunta
    route_reason: str | None  # Por qué se eligió esa ruta

    # Retrieval
    retrieved_chunks: list[dict]  # Resultados de pgvector
    web_results: list[dict]  # Resultados web (F3+)

    # Contexto ensamblado
    context: str  # Texto del contexto para el LLM
    conversation_history: list[dict]  # Mensajes anteriores

    # Output
    response: str  # Respuesta final
    citations: list[dict]  # Citas formateadas

    # Tracing
    trace_id: str | None