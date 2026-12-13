"""Streaming SSE de eventos del agente LangGraph.

Emite eventos para que el frontend muestre feedback en vivo.
"""

from __future__ import annotations

import json
import logging
from typing import AsyncGenerator

from langgraph.graph import StateGraph

from backend.agent.state import AgentState
from backend.memory import save_exchange

logger = logging.getLogger(__name__)


_NODE_LABELS = {
    "input_guard": "🛡️ Verificando pregunta",
    "router": "🧠 Clasificando pregunta",
    "rag_tool": "📚 Buscando en documentación",
    "web_search": "🌐 Buscando en la web",
    "gather": "📎 Ensamblando contexto",
    "synthesize": "✍️ Generando respuesta",
    "output_guard": "✅ Verificando respuesta",
}


async def stream_agent_events(
    agent: StateGraph,
    initial_state: AgentState,
    config: dict | None = None,
) -> AsyncGenerator[str, None]:
    """Genera eventos SSE durante la ejecución del grafo.

    Usa astream_events con v2 para obtener eventos de nodos.
    El estado final se captura del último evento on_chain_end.
    """
    final_state: AgentState | None = None

    try:
        async for event in agent.astream_events(initial_state, config, version="v2"):
            kind = event.get("event", "")
            name = event.get("name", "")

            # ── Node start ──
            if kind == "on_chain_start" and name in _NODE_LABELS:
                yield _sse("node_start", {
                    "node": name,
                    "label": _NODE_LABELS[name],
                })

            # ── Node end ──
            elif kind == "on_chain_end" and name in _NODE_LABELS:
                yield _sse("node_end", {
                    "node": name,
                    "label": _NODE_LABELS[name],
                })

                # Estado final: termina output_guard, o input_guard si bloqueó
                # (en ese caso el grafo termina ahí y output_guard nunca corre).
                if name in ("output_guard", "input_guard"):
                    data = event.get("data", {}) or {}
                    output = data.get("output") or {}
                    if isinstance(output, dict) and (
                        name == "output_guard" or output.get("guard_blocked")
                    ):
                        final_state = output

            # ── Tokens emitidos por synthesize (adispatch_custom_event) ──
            elif kind == "on_custom_event" and name == "token":
                text = (event.get("data") or {}).get("text", "")
                if text:
                    yield _sse("token", {"text": text})

            # ── Token streaming de modelos LangChain (si se usaran) ──
            elif kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk", {})
                if chunk and hasattr(chunk, "content"):
                    content = chunk.content or ""
                    if content:
                        yield _sse("token", {"text": content})

        # ── Done: si no tenemos final_state del evento, invocar de nuevo
        if final_state is None:
            result = await agent.ainvoke(initial_state, config)
            final_state = result if isinstance(result, dict) else {}

        final_state = final_state or {}
        response = final_state.get("response", "")
        route = final_state.get("route", "rag")

        # Igual que ask(): persistir el intercambio para que la sesión tenga memoria.
        session_id = initial_state.get("session_id")
        if session_id and response and not final_state.get("guard_blocked"):
            try:
                await save_exchange(
                    session_id,
                    initial_state["question"],
                    response,
                    metadata={"route": route},
                )
            except Exception:
                logger.exception("No se pudo guardar el historial de la sesión")

        yield _sse("done", {
            "response": response,
            # None cuando el input guard bloqueó la pregunta
            "route": route,
            "citations": final_state.get("citations", []),
            "chunks_count": len(final_state.get("retrieved_chunks", [])),
            "hallucination_warning": final_state.get("hallucination_warning"),
        })

    except Exception as e:
        yield _sse("error", {"message": str(e)})


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"