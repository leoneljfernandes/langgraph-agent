"""Synthesize node: genera la respuesta final con el LLM."""

from __future__ import annotations

from langchain_core.callbacks.manager import adispatch_custom_event
from openai import AsyncOpenAI

from backend.config import settings
from backend.metrics import record_llm_usage
from backend.agent.state import AgentState

SYSTEM_PROMPT = """Eres un asistente de documentación técnica especializado en LangChain, LangGraph, MCP y el ecosistema de agentes LLM.

Reglas:
1. Respondé SOLO con la información presente en el contexto y el historial que te doy abajo.
2. Si la pregunta es sobre la conversación misma (ej: "cómo me llamo", "qué pregunté antes"), usá el historial.
3. Si la pregunta es técnica y el contexto no contiene la respuesta, decí "No encontré información sobre esto en la documentación disponible."
4. Cada afirmación técnica debe ir seguida de una cita al fragmento fuente: [N°].
5. Si usás múltiples fragmentos, citá cada uno individualmente.
6. Respondé en español, claro y conciso.
7. Si corresponde, incluí ejemplos de código del contexto.
8. No alucines APIs, funciones o comportamientos que no estén en el contexto.

{history}

Contexto disponible:
{context}

Pregunta del usuario: {question}"""


def _get_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )


async def synthesize_node(state: AgentState) -> AgentState:
    """Genera la respuesta usando el LLM con el contexto ensamblado."""
    context = state.get("context", "")
    question = state["question"]

    # Preparar historial como bloque de texto
    history = state.get("conversation_history", [])
    history_text = ""
    if history:
        lines = []
        for m in history[-6:]:  # últimos 3 exchanges
            role = "Usuario" if m["role"] == "user" else "Asistente"
            content = m["content"][:500]  # truncar para no saturar
            lines.append(f"{role}: {content}")
        history_text = "Historial de la conversación:\n" + "\n".join(lines)

    if not context and not history_text:
        response = "No encontré información relevante en la documentación disponible."
        return {**state, "response": response}

    prompt = SYSTEM_PROMPT.format(
        context=context or "(sin contexto documental)",
        history=history_text or "(sin historial previo)",
        question=question,
    )

    client = _get_client()
    stream = await client.chat.completions.create(
        model=settings.chat_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2000,
        stream=True,
        stream_options={"include_usage": True},  # el último chunk trae usage
    )

    parts: list[str] = []
    async for chunk in stream:
        if getattr(chunk, "usage", None):
            record_llm_usage("synthesize", chunk.usage)
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        if delta:
            parts.append(delta)
            # Lo recoge backend/agent/stream.py (on_custom_event) → evento SSE "token".
            # Fuera de un grafo con callbacks (p. ej. ainvoke sin stream) es un no-op.
            await adispatch_custom_event("token", {"text": delta})

    answer = "".join(parts)

    return {
        **state,
        "response": answer,
    }