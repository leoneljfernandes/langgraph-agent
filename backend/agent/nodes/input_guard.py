"""Input Guard node: filtra preguntas fuera de tema o con injection.

Se ejecuta antes que el router. Si bloquea, el grafo termina
directamente sin ejecutar el resto de los nodos.
"""

from __future__ import annotations

from backend.agent.state import AgentState
from backend.guardrails.input import check_input, BLOCKED_RESPONSES


async def input_guard_node(state: AgentState) -> AgentState:
    """Evalúa la pregunta y bloquea si es necesario."""
    question = state["question"]

    verdict, reason = await check_input(question)

    if verdict == "pass":
        return {
            **state,
            "guard_blocked": False,
            "guard_reason": None,
            "guard_verdict": "pass",
        }

    # Bloqueado
    blocked_response = BLOCKED_RESPONSES.get(
        verdict,
        "Lo siento, no puedo responder esa pregunta.",
    )

    return {
        **state,
        "guard_blocked": True,
        "guard_reason": reason,
        "guard_verdict": verdict,
        "response": blocked_response,
    }
