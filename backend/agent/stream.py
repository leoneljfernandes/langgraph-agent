"""Streaming SSE de eventos del agente LangGraph.

Emite eventos para que el frontend muestre feedback en vivo.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import nullcontext
from typing import AsyncGenerator

from langgraph.graph import StateGraph
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from backend.agent.instrumentation import (
    agent_run_span,
    current_trace_id,
    log_run_finished,
    set_run_output,
)
from backend.agent.state import AgentState
from backend.config import settings
from backend.memory import save_exchange
from backend.metrics import record_agent_run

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

    El grafo corre en una tarea aparte (`_run_graph`) que deja los SSE en una
    cola; este generador solo la vacía. Si el consumidor cierra el generador
    (cliente desconectado) o se cancela, se cancela la tarea del grafo y se
    espera a que termine, así no queda trabajo huérfano ni se guarda nada.
    """
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    task = asyncio.create_task(_run_graph(agent, initial_state, config, queue))
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
    finally:
        if not task.done():
            task.cancel()
        # asyncio.wait no relanza la excepción de la tarea; si es el consumidor
        # el que vuelve a recibir una cancelación aquí, esa sí se propaga.
        await asyncio.wait({task})


async def _run_graph(
    agent: StateGraph,
    initial_state: AgentState,
    config: dict | None,
    queue: asyncio.Queue[str | None],
) -> None:
    """Corre el grafo una sola vez y pone los SSE en la cola; al final, `None`.

    El estado final sale del `on_chain_end` de la corrida raíz (`parent_ids`
    vacío), cuyo `data.output` es el estado completo. El grafo nunca se
    re-ejecuta: si ese evento no llega, se emite `error` y no se guarda nada.

    Todo corre dentro del span raíz `agent.run`. La tarea copia el contexto al
    crearse, así que el span cuelga del request HTTP que la lanzó. Una
    excepción que sale del `with` la registra el propio span (status ERROR).

    Con `output_guard_mode="verify"` no se encolan eventos `token`: el texto sin
    revisar no sale del backend y la respuesta viaja completa en `done`.
    """
    final_state: AgentState | None = None
    span = None
    started = time.perf_counter()
    stream_tokens = settings.output_guard_mode != "verify"
    try:
        # Dentro del try: si abrir el span falla, la cola igual se cierra.
        with agent_run_span(
            "stream", initial_state.get("session_id"), initial_state["question"]
        ) as span:
            # El llamador arma el estado antes de que exista el span: se completa aquí
            trace_id = current_trace_id()
            state = {**initial_state, "trace_id": trace_id}
            async for event in agent.astream_events(state, config, version="v2"):
                kind = event.get("event", "")
                name = event.get("name", "")

                # ── Fin de la corrida raíz: trae el estado final completo ──
                if kind == "on_chain_end" and event.get("parent_ids") == []:
                    output = (event.get("data") or {}).get("output")
                    if isinstance(output, dict):
                        final_state = output

                # ── Node start ──
                elif kind == "on_chain_start" and name in _NODE_LABELS:
                    queue.put_nowait(_sse("node_start", {
                        "node": name,
                        "label": _NODE_LABELS[name],
                    }))

                # ── Node end ──
                elif kind == "on_chain_end" and name in _NODE_LABELS:
                    queue.put_nowait(_sse("node_end", {
                        "node": name,
                        "label": _NODE_LABELS[name],
                    }))

                # ── Tokens emitidos por synthesize (adispatch_custom_event) ──
                elif stream_tokens and kind == "on_custom_event" and name == "token":
                    text = (event.get("data") or {}).get("text", "")
                    if text:
                        queue.put_nowait(_sse("token", {"text": text}))

                # ── Token streaming de modelos LangChain (si se usaran) ──
                elif stream_tokens and kind == "on_chat_model_stream":
                    chunk = (event.get("data") or {}).get("chunk", {})
                    if chunk and hasattr(chunk, "content"):
                        content = chunk.content or ""
                        if content:
                            queue.put_nowait(_sse("token", {"text": content}))

            if final_state is None:
                span.set_status(Status(StatusCode.ERROR, "sin estado final"))
                queue.put_nowait(_sse("error", {"message": "El agente terminó sin estado final"}))
                return

            response = final_state.get("response", "")
            set_run_output(span, response)
            record_agent_run(final_state, "stream")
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

            queue.put_nowait(_sse("done", {
                "response": response,
                # None cuando el input guard bloqueó la pregunta
                "route": route,
                "citations": final_state.get("citations", []),
                "chunks_count": len(final_state.get("retrieved_chunks", [])),
                "hallucination_warning": final_state.get("hallucination_warning"),
                "trace_id": trace_id,
            }))
            log_run_finished(logger, route, session_id, started)

    except Exception as e:
        # Si el span raíz llegó a abrirse, ya registró la excepción (status ERROR)
        # Se reactiva solo como contexto, para que el log lleve su trace_id
        with trace.use_span(span) if span else nullcontext():
            logger.exception("Error durante el streaming del agente")
        queue.put_nowait(_sse("error", {"message": str(e)}))
    finally:
        # Siempre se cierra la cola, también si la tarea se cancela.
        queue.put_nowait(None)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"