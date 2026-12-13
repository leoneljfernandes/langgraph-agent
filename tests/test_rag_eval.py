"""RAGAS tiene que evaluar el agente real (el grafo), no un pipeline paralelo."""

from __future__ import annotations

import asyncio
import json

import pytest

from backend.agent import AgentResult, ask
from backend.agent.nodes import input_guard, output_guard, router
from backend.agent.nodes.output_guard import HALLUCINATION_NOTE_MARKER
from backend.config import Settings, settings
from backend.guardrails.output import SOURCES_BLOCK_MARKER, ensure_citations
from tests import eval_runner, rag_eval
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


def test_run_agent_drops_the_appended_sources_block(monkeypatch):
    cites = [{"index": 1, "title": "Docs"}]
    answer = ensure_citations("Texto del modelo", cites, [CHUNK])
    assert answer != "Texto del modelo" and SOURCES_BLOCK_MARKER in answer
    monkeypatch.setattr(rag_eval, "agent_ask", fake_ask_returning(
        AgentResult(answer=answer + HALLUCINATION_NOTE_MARKER + " x", contexts=["c1"])))
    assert asyncio.run(rag_eval.run_agent("q"))["answer"] == "Texto del modelo"


# ── Juez distinto del generador ─────────────────────────────

@pytest.fixture
def judge_setup(monkeypatch):
    """_init_ragas sin .env, sin red y sin la telemetría de ragas."""
    import ragas.llms.base

    monkeypatch.setattr(ragas.llms.base, "track", lambda *a, **k: None)
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "chat_model", "openai/gpt-4o-mini")
    monkeypatch.setattr(settings, "eval_judge_model", "anthropic/claude-haiku-5.5")


def test_ragas_judge_is_not_the_generator(judge_setup, monkeypatch):
    seen = []
    real = rag_eval.llm_factory

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(rag_eval, "llm_factory", spy)
    rag_eval._init_ragas()
    assert seen[0][0][0] == settings.eval_judge_model != settings.chat_model


def test_claude_judge_is_called_without_sampling_params(judge_setup):
    llm, _ = rag_eval._init_ragas()
    params = llm._map_provider_params()
    assert "temperature" not in params and "top_p" not in params
    assert params["max_tokens"] == 4096


def test_other_judges_keep_the_deterministic_defaults(judge_setup, monkeypatch):
    monkeypatch.setattr(settings, "eval_judge_model", "openai/gpt-4o")
    llm, _ = rag_eval._init_ragas()
    assert llm._map_provider_params()["temperature"] == 0.01


@pytest.mark.parametrize("value", [None, ""])
def test_judge_model_default(value, monkeypatch):
    # La CI define la variable vacía cuando no está configurada en el repo
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    if value is not None:
        monkeypatch.setenv("EVAL_JUDGE_MODEL", value)
    assert Settings().eval_judge_model == "anthropic/claude-haiku-5.5"


def test_judge_model_from_env(monkeypatch):
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "openai/gpt-4o")
    assert Settings().eval_judge_model == "openai/gpt-4o"


def _assert_names_both(report: dict):
    assert report["generator_model"] == settings.chat_model
    assert report["judge_model"] == settings.eval_judge_model


def test_json_report_names_both_models(judge_setup, capsys):
    rag_eval.print_json_report([], 1.0)
    _assert_names_both(json.loads(capsys.readouterr().out))
    _assert_names_both(eval_runner.build_json_report([], [], [], 1.0))


def test_text_report_names_both_models(judge_setup, capsys):
    result = {"id": "x", "faithfulness": 1.0, "context_precision": 1.0,
              "context_recall": 1.0, "answer_relevancy": 1.0}
    for printer in (lambda: rag_eval.print_summary([result], 1.0),
                    lambda: eval_runner.print_full_report([], [], [result], 1.0)):
        printer()
        out = capsys.readouterr().out
        assert settings.chat_model in out and settings.eval_judge_model in out
