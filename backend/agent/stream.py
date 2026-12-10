"""Streaming SSE de eventos del agente LangGraph.

Emite eventos para que el frontend muestre feedback en vivo.
"""

from __future__ import annotations

import json
from typing import AsyncGenerator

from langgraph.graph import StateGraph

from backend.agent.state import AgentState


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
    config: dict,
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

                # Guardar estado final cuando termina output_guard
                if name == "output_guard":
                    data = event.get("data", {}) or {}
                    output = data.get("output") or {}
                    if isinstance(output, dict):
                        final_state = output

            # ── Token streaming del LLM ──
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

        yield _sse("done", {
            "response": (final_state or {}).get("response", ""),
            "route": (final_state or {}).get("route", "rag"),
            "citations": (final_state or {}).get("citations", []),
            "chunks_count": len((final_state or {}).get("retrieved_chunks", [])),
        })

    except Exception as e:
        yield _sse("error", {"message": str(e)})


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"