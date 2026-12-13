"""RAGAS tiene que evaluar el agente real (el grafo), no un pipeline paralelo."""

from __future__ import annotations

import asyncio

import pytest

from backend.agent import AgentResult, ask
from backend.agent.nodes import input_guard, output_guard, router
from backend.agent.nodes.output_guard import HALLUCINATION_NOTE_MARKER
from tests import rag_eval
from tests.test_graph_routes import CHUNK, FakeRouterClient, stub_services  # noqa: F401


def fake_ask_returning(result: AgentResult):
    async def fake(question: str) -> AgentResult:
        return result

    return fake


def test_run_agent_goes_through_the_graph(monkeypatch):
    monkeypatch.setattr(rag_eval, "agent_ask", fake_ask_returning(
        AgentResult(answer="A [1]" + HALLUCINATION_NOTE_MARKER + " x", contexts=["c1"], route="rag")))
    out = asyncio.run(rag_eval.run_agent("q"))
    assert out == {"answer": "A [1]", "contexts": ["c1"], "route": "rag", "sources": []}


def test_run_agent_sources_come_from_citations(monkeypatch):
    cite = {"index": 1, "title": "Docs", "source_url": "https://docs.example", "snippet": "s"}
    monkeypatch.setattr(rag_eval, "agent_ask", fake_ask_returning(
        AgentResult(answer="A [1]", citations=[cite], contexts=["c1"])))
    out = asyncio.run(rag_eval.run_agent("q"))
    assert out["sources"] == [{"title": "Docs", "source_url": "https://docs.example"}]


def _ask(route, monkeypatch) -> AgentResult:
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient(route))
    return asyncio.run(ask("¿Qué es StateGraph?"))


def test_ask_returns_contexts_from_chunks_and_web(stub_services, monkeypatch):  # noqa: F811
    result = _ask("both", monkeypatch)
    assert len(result.contexts) == 2 and result.contexts[1].startswith("LangGraph 0.4\n")
    assert result.contexts[0] == CHUNK["content"]
    assert result.hallucination_warning is None


def test_ask_returns_hallucination_warning(stub_services, monkeypatch):  # noqa: F811
    async def warn(*a, **k):
        return "dato sin respaldo"

    monkeypatch.setattr(output_guard, "check_hallucination", warn)
    result = _ask("rag", monkeypatch)
    assert result.hallucination_warning == "dato sin respaldo"
    assert HALLUCINATION_NOTE_MARKER in result.answer


def test_blocked_query_scores_zero_without_calling_ragas(stub_services, monkeypatch):  # noqa: F811
    async def blocked(q):
        return "blocked_topic", "fuera de tema"

    monkeypatch.setattr(input_guard, "check_input", blocked)
    # llm=None: si intentara puntuar con RAGAS, fallaría
    scores = asyncio.run(rag_eval.eval_rag_query(
        None, {"id": "x", "question": "¿Qué es StateGraph?", "ground_truth": "g"}))
    assert scores["faithfulness"] == 0.0 and scores["chunks_retrieved"] == 0
    assert scores["route"] is None  # sin ruta: la cortó el input guard


@pytest.mark.parametrize("route", ["web", "both"])
def test_eval_result_reports_the_route(route, stub_services, monkeypatch):  # noqa: F811
    async def score(*a, **k):
        return 1.0

    for name in ("faithfulness", "context_precision", "context_recall", "answer_relevancy"):
        monkeypatch.setattr(rag_eval, f"score_{name}", score)
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient(route))
    scores = asyncio.run(rag_eval.eval_rag_query(
        None, {"id": "x", "question": "¿Qué es StateGraph?", "ground_truth": "g"}))
    assert scores["route"] == route and scores["chunks_retrieved"] >= 1
