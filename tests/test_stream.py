"""Tests del streaming SSE (sin API keys: el LLM y Supabase están simulados)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from langgraph.graph import END, StateGraph

from backend.agent import stream as stream_mod
from backend.agent.nodes import synthesize as synth_mod
from backend.agent.state import AgentState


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
    return {
        "question": question, "session_id": session_id, "guard_blocked": False,
        "guard_reason": None, "guard_verdict": None, "route": None, "route_reason": None,
        "retrieved_chunks": [], "web_results": [], "context": "ctx", "conversation_history": [],
        "response": "", "citations": [], "hallucination_warning": None, "trace_id": None,
    }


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
