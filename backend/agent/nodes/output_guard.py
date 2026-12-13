"""Output guard node: verifica respuesta contra el contexto.

Ejecuta dos validaciones:
1. Citas: agrega fuentes si faltan
2. Alucinación: detecta afirmaciones no respaldadas
"""

from __future__ import annotations

from backend.agent.history import format_history
from backend.agent.state import AgentState
from backend.guardrails.output import check_hallucination, ensure_citations
from backend.metrics import HALLUCINATION_WARNINGS

# Inicio de la nota que agrega el guard; las evals cortan la respuesta acá.
HALLUCINATION_NOTE_MARKER = "\n\n---\n⚠️ **Nota:**"


async def output_guard_node(state: AgentState) -> AgentState:
    """Verifica y mejora la respuesta antes de entregarla."""
    response = state.get("response", "")
    citations = state.get("citations", [])
    chunks = state.get("retrieved_chunks", [])
    context = state.get("context", "")

    # 1. Asegurar citas
    response = ensure_citations(response, citations, chunks)

    # 2. Detectar posible alucinación
    # El juez también ve el historial: lo que sale de la conversación está respaldado.
    history_text = format_history(state.get("conversation_history", []))
    warning = await check_hallucination(response, f"{context}\n\n{history_text}".strip())

    # Si hay warning, lo agregamos como nota al final
    if warning:
        HALLUCINATION_WARNINGS.inc()
        response += (
            f"{HALLUCINATION_NOTE_MARKER} Se detectó una posible afirmación "
            "no verificada en los documentos disponibles. "
            "Verificá la información con la fuente oficial."
        )

    return {
        **state,
        "response": response,
        "hallucination_warning": warning,
    }
