"""Tests del streaming SSE (sin API keys: el LLM y Supabase están simulados)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from langgraph.graph import END, StateGraph

from backend.agent import stream as stream_mod
from backend.agent.nodes import synthesize as synth_mod
from backend.agent.state import AgentState, initial_state


def parse(raw: list[str]) -> list[tuple[str, dict]]:
    out = []
    for block in raw:
        ev, data = block.strip().split("\n", 1)
        out.append((ev.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def run_stream(graph, state):
    async def go():
        return [c async for c in stream_mod.stream_agent_events(graph, state, {"configurable": {"thread_id": "t"}})]

    return parse(asyncio.run(go()))


def base_state(question="¿Qué es StateGraph?", session_id="s1") -> AgentState:
    return initial_state(question, session_id, []) | {"context": "ctx"}


class FakeOpenAI:
    """AsyncOpenAI falso que devuelve el texto en chunks."""

    def __init__(self, pieces):
        async def create(**kwargs):
            assert kwargs["stream"] is True

            async def gen():
                yield SimpleNamespace(choices=[])  # chunk sin choices (usage) debe ignorarse
                for p in pieces:
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))])

            return gen()

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def build_graph(blocked=False):
    async def input_guard(state):
        return {**state, "guard_blocked": blocked, "response": "Solo documentación." if blocked else ""}

    async def output_guard(state):
        return {**state, "route": "rag", "hallucination_warning": "algo dudoso"}

    g = StateGraph(AgentState)
    g.add_node("input_guard", input_guard)
    g.add_node("synthesize", synth_mod.synthesize_node)
    g.add_node("output_guard", output_guard)
    g.set_entry_point("input_guard")
    g.add_conditional_edges("input_guard", lambda s: END if s["guard_blocked"] else "synthesize")
    g.add_edge("synthesize", "output_guard")
    g.add_edge("output_guard", END)
    return g.compile()


def test_tokens_stream_and_exchange_saved(monkeypatch):
    monkeypatch.setattr(synth_mod, "_get_client", lambda: FakeOpenAI(["Hola ", "mundo"]))
    saved = []

    async def fake_save(*a, **kw):
        saved.append((a, kw))

    monkeypatch.setattr(stream_mod, "save_exchange", fake_save)
    events = run_stream(build_graph(), base_state())

    assert [d["text"] for e, d in events if e == "token"] == ["Hola ", "mundo"]
    name, done = events[-1]
    assert name == "done" and done["route"] == "rag"
    assert done["hallucination_warning"] == "algo dudoso"
    assert saved and saved[0][0][:3] == ("s1", "¿Qué es StateGraph?", "Hola mundo")


def test_blocked_question_does_not_rerun_graph_nor_save(monkeypatch):
    saved = []

    async def fake_save(*a, **kw):
        saved.append(a)

    monkeypatch.setattr(stream_mod, "save_exchange", fake_save)
    graph = build_graph(blocked=True)
    calls = {"n": 0}
    orig = graph.ainvoke

    async def counting(*a, **kw):
        calls["n"] += 1
        return await orig(*a, **kw)

    graph.ainvoke = counting  # el fallback de re-ejecución no debe usarse
    events = run_stream(graph, base_state("dame una receta de pizza"))

    name, done = events[-1]
    assert name == "done" and done["route"] is None
    assert done["response"] == "Solo documentación."
    assert calls["n"] == 0 and saved == []


def test_save_failure_does_not_break_stream(monkeypatch):
    monkeypatch.setattr(synth_mod, "_get_client", lambda: FakeOpenAI(["ok"]))

    async def boom(*a, **kw):
        raise RuntimeError("supabase caído")

    monkeypatch.setattr(stream_mod, "save_exchange", boom)
    events = run_stream(build_graph(), base_state())
    assert events[-1][0] == "done"


def _capture_saves(monkeypatch) -> list:
    saved: list = []

    async def fake_save(*a, **kw):
        saved.append(a)

    monkeypatch.setattr(stream_mod, "save_exchange", fake_save)
    return saved


def test_graph_runs_exactly_once(monkeypatch):
    monkeypatch.setattr(synth_mod, "_get_client", lambda: FakeOpenAI(["ok"]))
    _capture_saves(monkeypatch)
    calls = {"n": 0}

    async def counting_guard(state):
        calls["n"] += 1
        return {**state, "guard_blocked": False}

    g = StateGraph(AgentState)
    g.add_node("input_guard", counting_guard)
    g.add_node("synthesize", synth_mod.synthesize_node)
    g.set_entry_point("input_guard")
    g.add_edge("input_guard", "synthesize")
    g.add_edge("synthesize", END)
    graph = g.compile()

    async def fail(*a, **kw):
        raise AssertionError("el grafo no debe re-ejecutarse con ainvoke")

    graph.ainvoke = fail
    events = run_stream(graph, base_state())

    assert calls["n"] == 1
    name, done = events[-1]
    assert name == "done" and done["response"] == "ok"


class NoRootEventGraph:
    """Grafo falso: emite eventos de nodos pero nunca el on_chain_end raíz."""

    def __init__(self):
        self.ainvoke_calls = 0

    async def astream_events(self, state, config=None, version="v2"):
        yield {"event": "on_chain_start", "name": "LangGraph", "parent_ids": [], "data": {}}
        yield {"event": "on_chain_start", "name": "input_guard", "parent_ids": ["root"], "data": {}}
        yield {
            "event": "on_chain_end",
            "name": "input_guard",
            "parent_ids": ["root"],
            "data": {"output": {**state, "response": "parcial"}},
        }

    async def ainvoke(self, *a, **kw):
        self.ainvoke_calls += 1
        return {"response": "re-ejecutado"}


def test_missing_root_event_emits_error_without_rerun(monkeypatch):
    saved = _capture_saves(monkeypatch)
    fake_graph = NoRootEventGraph()
    events = run_stream(fake_graph, base_state())

    assert events[-1] == ("error", {"message": "El agente terminó sin estado final"})
    assert not any(e == "done" for e, _ in events)
    assert fake_graph.ainvoke_calls == 0 and saved == []


def build_blocking_graph(flags: dict):
    """Grafo cuyo primer nodo se bloquea para siempre; marca si lo cancelaron."""

    async def input_guard(state):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            flags["cancelled"] = True
            raise
        return state

    g = StateGraph(AgentState)
    g.add_node("input_guard", input_guard)
    g.set_entry_point("input_guard")
    g.add_edge("input_guard", END)
    return g.compile()


def test_client_disconnect_cancels_graph(monkeypatch):
    saved = _capture_saves(monkeypatch)
    flags = {"cancelled": False}
    blocking_graph = build_blocking_graph(flags)

    async def go():
        gen = stream_mod.stream_agent_events(blocking_graph, base_state(), {})
        first = await gen.__anext__()  # primer node_start
        await gen.aclose()
        await asyncio.sleep(0.1)
        return first, flags["cancelled"]

    first, cancelled = asyncio.run(go())
    assert first.startswith("event: node_start")
    assert cancelled is True and saved == []


def test_consumer_cancellation_cancels_graph(monkeypatch):
    saved = _capture_saves(monkeypatch)
    flags = {"cancelled": False}
    blocking_graph = build_blocking_graph(flags)

    async def go():
        started = asyncio.Event()

        async def consume():
            async for _ in stream_mod.stream_agent_events(blocking_graph, base_state(), {}):
                started.set()

        consumer = asyncio.create_task(consume())
        await started.wait()
        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(0.1)
        return flags["cancelled"]

    assert asyncio.run(go()) is True and saved == []
