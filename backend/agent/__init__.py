"""Agente LangGraph: orquestación del pipeline RAG + routing + memoria."""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.agent.graph import agent
from backend.agent.state import initial_state
from backend.memory import load_history, save_exchange
from backend.tracing import observe_if_enabled as observe


@dataclass
class AgentResult:
    answer: str
    citations: list[dict] = field(default_factory=list)
    route: str = "rag"
    route_reason: str = ""
    chunks_count: int = 0


@observe(name="agent_pipeline", as_type="chain")
async def ask(question: str, session_id: str | None = None) -> AgentResult:
    """Ejecuta el agente LangGraph completo.

    1. Carga historial de la sesión (si existe)
    2. Ejecuta el grafo con el estado inicial
    3. Guarda el exchange en la base
    """
    # 1. Cargar historial
    history = []
    if session_id:
        history = await load_history(session_id)

    # 2. Ejecutar el grafo
    result = await agent.ainvoke(initial_state(question, session_id, history))

    # 3. Guardar en memoria
    if session_id:
        await save_exchange(
            session_id,
            question,
            result.get("response", ""),
            metadata={"route": result.get("route")},
        )

    return AgentResult(
        answer=result.get("response", ""),
        citations=result.get("citations", []),
        route=result.get("route", "rag"),
        route_reason=result.get("route_reason", ""),
        chunks_count=len(result.get("retrieved_chunks", [])),
    )