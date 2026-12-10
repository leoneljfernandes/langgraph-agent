"""Agente LangGraph: orquestación del pipeline RAG + routing + memoria."""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.agent.graph import agent
from backend.agent.state import AgentState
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

    # 2. Estado inicial
    initial_state: AgentState = {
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
        "trace_id": None,
    }

    # 3. Ejecutar el grafo
    # Usamos un thread_id para que LangGraph persista el estado
    config = {"configurable": {"thread_id": session_id or "default"}}
    result = await agent.ainvoke(initial_state, config=config)

    # 4. Guardar en memoria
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