"""Output guard node: verifica respuesta contra el contexto.

Ejecuta dos validaciones:
1. Citas: agrega fuentes si faltan
2. Alucinación: detecta afirmaciones no respaldadas
"""

from __future__ import annotations

from backend.agent.state import AgentState
from backend.guardrails.output import check_hallucination, ensure_citations


async def output_guard_node(state: AgentState) -> AgentState:
    """Verifica y mejora la respuesta antes de entregarla."""
    response = state.get("response", "")
    citations = state.get("citations", [])
    chunks = state.get("retrieved_chunks", [])
    context = state.get("context", "")

    # 1. Asegurar citas
    response = ensure_citations(response, citations, chunks)

    # 2. Detectar posible alucinación
    warning = await check_hallucination(response, context)

    # Si hay warning, lo agregamos como nota al final
    if warning:
        response += (
            f"\n\n---\n⚠️ **Nota:** Se detectó una posible afirmación "
            f"no verificada en los documentos disponibles. "
            f"Verificá la información con la fuente oficial."
        )

    return {
        **state,
        "response": response,
        "hallucination_warning": warning,
    }
