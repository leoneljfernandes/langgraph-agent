"""Output guard node: verifica que la respuesta tenga citas válidas."""

from __future__ import annotations

import re

from backend.agent.state import AgentState


async def output_guard_node(state: AgentState) -> AgentState:
    """Verifica que la respuesta tenga citas a los fragmentos usados.

    Si la respuesta no tiene citas pero usamos chunks, agrega
    una advertencia. Si hay chunks pero el LLM dijo que no encontró
    información, no modifica nada.
    """
    response = state.get("response", "")
    citations = state.get("citations", [])
    chunks = state.get("retrieved_chunks", [])

    # Buscar referencias a [N] en la respuesta
    found_citations = re.findall(r"\[(\d+)\]", response)

    # Si hay chunks pero la respuesta no los cita
    if chunks and not found_citations and "no encontré" not in response.lower():
        # Agregar citas al final si el LLM no las puso
        if citations:
            source_list = "\n".join(
                f"[{c['index']}] {c['title']}"
                for c in citations[:5]
            )
            response += f"\n\n---\n**Fuentes:**\n{source_list}"

    # Si hay chunks pero el LLM dijo que no encontró, no tocamos
    # (puede pasar si el chunk no contenía la respuesta específica)

    return {
        **state,
        "response": response,
    }