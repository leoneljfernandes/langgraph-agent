"""Ejecuta el grafo REAL compilado (backend.agent.graph.agent) por cada ruta.

Solo se simulan los servicios externos (LLM, embeddings, pgvector, MCP), así que
no requiere API keys. Detecta errores de composición del grafo, p. ej. nodos
paralelos que escriben el mismo canal de estado.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.agent import ask
from backend.agent.graph import agent
from backend.agent.nodes import input_guard, output_guard, rag_tool, router, synthesize, web_search
from backend.agent.nodes.gather import build_citations
from backend.agent.state import AgentState, initial_state
from tests.test_stream import FakeOpenAI, base_state

CHUNKS = [{"id": "c1", "title": "StateGraph docs", "source_url": "https://docs.example/sg",
           "content": "StateGraph es un grafo de estado compartido.", "similarity": 0.9}]
WEB = "1. LangGraph 0.4\n   Nueva versión estable.\n   https://github.com/langchain-ai/langgraph\n"
CHUNK = CHUNKS[0]
WEB_R = {"title": "LangGraph 0.4", "snippet": "Nueva versión estable.",
         "url": "https://github.com/langchain-ai/langgraph"}


class FakeRouterClient:
    def __init__(self, route):
        create = lambda **kw: SimpleNamespace(  # noqa: E731
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"{route}|test"))]
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


class FakeMCP:
    async def call_tool(self, **kw):
        return WEB


@pytest.fixture
def stub_services(monkeypatch):
    async def ok_input(q):
        return "pass", ""

    async def embed(text):
        return [0.0] * 3

    async def match(**kw):
        return CHUNKS

    async def no_warning(*a, **k):
        return None

    monkeypatch.setattr(input_guard, "check_input", ok_input)
    monkeypatch.setattr(rag_tool, "embed_text", embed)
    monkeypatch.setattr(rag_tool, "match_embeddings", match)
    monkeypatch.setattr(web_search, "get_mcp_client", lambda: FakeMCP())
    monkeypatch.setattr(synthesize, "_get_client", lambda: FakeOpenAI(["Respuesta [1]"]))
    monkeypatch.setattr(output_guard, "check_hallucination", no_warning)


def run(route, monkeypatch):
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient(route))
    cfg = {"configurable": {"thread_id": f"t-{route}"}}
    return asyncio.run(agent.ainvoke(base_state(session_id=None) | {"context": ""}, cfg))


@pytest.mark.parametrize("route", ["rag", "web", "both"])
def test_route_runs_end_to_end(route, stub_services, monkeypatch):
    out = run(route, monkeypatch)
    assert out["route"] == route
    assert "Respuesta [1]" in out["response"]
    assert bool(out["retrieved_chunks"]) == (route in ("rag", "both"))
    assert bool(out["web_results"]) == (route in ("web", "both"))


def test_web_results_become_numbered_citations(stub_services, monkeypatch):
    out = run("both", monkeypatch)
    cites = out["citations"]
    assert [c["kind"] for c in cites] == ["doc", "web"]
    assert [c["index"] for c in cites] == [1, 2]  # la web continúa la numeración RAG
    assert cites[1]["source_url"].startswith("https://github.com/")
    assert cites[1]["similarity"] is None
    assert "[2]" in out["context"]


def test_web_only_has_citations_starting_at_one(stub_services, monkeypatch):
    out = run("web", monkeypatch)
    assert [c["index"] for c in out["citations"]] == [1]


def test_build_citations_numbering():
    cites = build_citations([CHUNK, CHUNK], [WEB_R, WEB_R])
    assert [c["index"] for c in cites] == [1, 2, 3, 4]
    assert [c["kind"] for c in cites] == ["doc", "doc", "web", "web"]


def test_rag_tool_writes_only_chunks(stub_services):
    assert set(asyncio.run(rag_tool.rag_tool_node(base_state())).keys()) == {"retrieved_chunks"}


def test_citation_title_includes_section():
    c = build_citations([CHUNK | {"metadata": {"headings": "Graph API > Nodes"}}], [])[0]
    assert c["title"] == "StateGraph docs › Graph API > Nodes"


@pytest.mark.parametrize("extra", [{}, {"metadata": None}, {"metadata": {}}, {"metadata": {"headings": ""}}])
def test_citation_title_without_section(extra):
    # La migración que agrega `metadata` a match_embeddings puede no estar aplicada.
    assert build_citations([CHUNK | extra], [])[0]["title"] == "StateGraph docs"


def test_graph_has_no_checkpointer():
    assert agent.checkpointer is None


def test_initial_state_has_every_field():
    assert set(initial_state("q", None, []).keys()) == set(AgentState.__annotations__)


def test_initial_state_keeps_arguments():
    history = [{"role": "user", "content": "hola"}]
    state = initial_state("q", "s1", history, trace_id="abc")
    assert (state["question"], state["session_id"], state["trace_id"]) == ("q", "s1", "abc")
    assert state["conversation_history"] == history


def test_ask_runs_graph_without_thread_id(stub_services, monkeypatch):
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("rag"))
    result = asyncio.run(ask("¿Qué es StateGraph?"))
    assert "Respuesta [1]" in result.answer
    assert result.route == "rag" and result.chunks_count == 1
