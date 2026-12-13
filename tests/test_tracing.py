"""Tests de tracing: spans por nodo, span raíz y filtro de exportación a LangFuse.

Nada sale por la red: el provider global de los tests exporta a memoria
(fixture `spans` de conftest) y LangFuse queda desactivado.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import openai
import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from backend import llm, otel
from backend.agent import ask
from backend.agent import stream as stream_mod
from backend.agent.instrumentation import (
    AGENT_SCOPE,
    agent_run_span,
    current_trace_id,
    instrument_node,
)
from backend.agent.nodes import router
from backend.agent.nodes import synthesize as synth_mod
from backend.config import Settings, settings
from backend.tracing import export_to_langfuse
from tests.test_graph_routes import FakeRouterClient, run, stub_services  # noqa: F401
from tests.test_stream import FakeOpenAI, base_state, build_graph, run_stream

NODES = {"node.input_guard", "node.router", "node.rag_tool", "node.web_search",
         "node.gather", "node.synthesize", "node.output_guard"}


@pytest.fixture
def langfuse_on(monkeypatch):
    """LangFuse "activo" solo en settings: ningún test llega a crear un cliente real."""
    monkeypatch.setattr(settings, "langfuse_public_key", "pk")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk")


def by_name(spans):
    return {s.name: s for s in spans.get_finished_spans()}


def test_each_node_produces_a_child_span_of_agent_run(spans, stub_services, monkeypatch):
    with agent_run_span("ask", None, "¿Qué es StateGraph?"):
        run("both", monkeypatch)
    names = {s.name for s in spans.get_finished_spans()}
    assert {"agent.run"} | NODES <= names
    assert len({s.context.trace_id for s in spans.get_finished_spans()}) == 1

    found = by_name(spans)
    root = found["agent.run"]
    assert all(found[n].parent.span_id == root.context.span_id for n in NODES)


def test_node_spans_carry_route_and_counts(spans, stub_services, monkeypatch):
    run("both", monkeypatch)
    found = by_name(spans)
    assert found["node.router"].attributes["agent.node"] == "router"
    assert found["node.router"].attributes["agent.route"] == "both"
    assert found["node.rag_tool"].attributes["rag.chunks"] == 1
    assert found["node.web_search"].attributes["web.results"] == 1
    assert "rag.chunks" not in found["node.input_guard"].attributes


def test_node_exception_marks_span_error(spans):
    async def boom(state):
        raise RuntimeError("falló el nodo")

    with pytest.raises(RuntimeError, match="falló el nodo"):
        asyncio.run(instrument_node("boom", boom)(base_state()))

    span = by_name(spans)["node.boom"]
    assert span.status.status_code == StatusCode.ERROR
    assert [e.name for e in span.events] == ["exception"]


def test_agent_run_span_attributes(spans, langfuse_on):
    with agent_run_span("stream", "s1", "¿pregunta?"):
        pass
    attrs = by_name(spans)["agent.run"].attributes
    assert attrs["langfuse.trace.name"] == "agent_pipeline"
    assert attrs["session.id"] == "s1"
    assert attrs["langfuse.trace.input"] == "¿pregunta?"
    assert attrs["agent.entrypoint"] == "stream"


def test_agent_run_span_without_session_has_no_session_id(spans):
    with agent_run_span("ask", None, "q"):
        pass
    assert "session.id" not in by_name(spans)["agent.run"].attributes


def test_ask_opens_root_span_with_output(spans, stub_services, langfuse_on, monkeypatch):
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("rag"))
    result = asyncio.run(ask("¿Qué es StateGraph?"))
    found = by_name(spans)
    attrs = found["agent.run"].attributes
    assert attrs["agent.entrypoint"] == "ask"
    assert attrs["langfuse.trace.output"] == result.answer
    assert found["node.synthesize"].parent.span_id == found["agent.run"].context.span_id


def test_stream_opens_root_span_with_output(spans, langfuse_on, monkeypatch):
    monkeypatch.setattr(synth_mod, "_get_client", lambda: FakeOpenAI(["Hola ", "mundo"]))

    async def no_save(*a, **kw):
        return None

    monkeypatch.setattr(stream_mod, "save_exchange", no_save)
    run_stream(build_graph(), base_state())
    attrs = by_name(spans)["agent.run"].attributes
    assert attrs["agent.entrypoint"] == "stream"
    assert attrs["session.id"] == "s1"
    assert attrs["langfuse.trace.output"] == "Hola mundo"


def test_run_span_omits_question_and_answer_without_langfuse(spans, stub_services, monkeypatch):
    # Sin LangFuse, el texto de la pregunta y la respuesta no viaja a Tempo
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("rag"))
    asyncio.run(ask("¿Qué es StateGraph?", session_id=None))
    attrs = by_name(spans)["agent.run"].attributes
    assert not [k for k in attrs if k.endswith((".input", ".output"))]
    assert attrs["langfuse.trace.name"] == "agent_pipeline"
    assert attrs["agent.entrypoint"] == "ask"


def test_stream_ends_with_error_when_root_span_fails(spans, monkeypatch):
    # Si abrir el span raíz falla, el consumidor recibe `error` y no se queda colgado
    def broken(*a, **kw):
        raise RuntimeError("sin span")

    monkeypatch.setattr(stream_mod, "agent_run_span", broken)
    events = run_stream(build_graph(), base_state())
    assert events == [("error", {"message": "sin span"})]


def test_stream_exception_marks_root_span_error(spans, monkeypatch):
    async def boom(**kw):
        raise RuntimeError("LLM caído")

    monkeypatch.setattr(synth_mod, "_get_client",
                        lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom))))
    events = run_stream(build_graph(), base_state())
    assert events[-1][0] == "error"
    root = by_name(spans)["agent.run"]
    assert root.status.status_code == StatusCode.ERROR
    assert "exception" in [e.name for e in root.events]


def test_cli_ask_initializes_tracing_before_asking(monkeypatch):
    from backend import cli, tracing
    import backend.agent as agent_pkg

    calls = []
    monkeypatch.setattr(otel, "init_tracing", lambda: calls.append("init_tracing"))
    monkeypatch.setattr(tracing, "init_langfuse", lambda: calls.append("init_langfuse"))

    async def fake_ask(q, session_id=None):
        calls.append("ask")
        return SimpleNamespace(route="rag", answer="ok", citations=[])

    monkeypatch.setattr(agent_pkg, "ask", fake_ask)
    answers = iter(["¿Qué es StateGraph?", "salir"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    cli._ask()
    assert calls == ["init_tracing", "init_langfuse", "ask"]


def test_current_trace_id(spans):
    assert current_trace_id() is None
    with agent_run_span("ask", None, "q") as span:
        tid = current_trace_id()
    assert tid == format(span.get_span_context().trace_id, "032x")
    assert len(tid) == 32


def test_langfuse_filter_keeps_agent_spans_and_drops_http(spans):
    with trace.get_tracer(AGENT_SCOPE).start_as_current_span("agent.run"):
        pass
    with trace.get_tracer("opentelemetry.instrumentation.fastapi").start_as_current_span("POST /api/ask"):
        pass
    found = by_name(spans)
    assert export_to_langfuse(found["agent.run"])
    assert not export_to_langfuse(found["POST /api/ask"])


def test_provider_installed_when_only_langfuse_enabled(monkeypatch):
    # Foco de revisión 4: LangFuse sin Tempo igual recibe los spans de los nodos
    assert otel._tracing_wanted("", True) == (True, False)
    assert otel._tracing_wanted("http://tempo:4317", False) == (True, True)
    assert otel._tracing_wanted("http://tempo:4317", True) == (True, True)

    installed, exporters = [], []
    monkeypatch.setattr(otel, "OTLP_ENDPOINT", "")
    monkeypatch.setattr(settings, "langfuse_public_key", "pk")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk")
    monkeypatch.setattr(otel.trace, "set_tracer_provider", installed.append)
    monkeypatch.setattr(otel, "OTLPSpanExporter", lambda **kw: exporters.append(kw))
    otel.init_tracing()
    assert len(installed) == 1 and exporters == []


def test_no_tracing_config_is_noop(monkeypatch):
    assert otel._tracing_wanted("", False) == (False, False)

    installed = []
    monkeypatch.setattr(otel, "OTLP_ENDPOINT", "")
    monkeypatch.setattr(otel.trace, "set_tracer_provider", installed.append)
    otel.init_tracing()
    assert installed == []


def test_langfuse_base_url_precedence(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "http://h")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://b")
    assert Settings().langfuse_base_url == "https://b"
    monkeypatch.delenv("LANGFUSE_BASE_URL")
    assert Settings().langfuse_base_url == "http://h"
    monkeypatch.delenv("LANGFUSE_HOST")
    assert Settings().langfuse_base_url == "https://cloud.langfuse.com"


def test_clients_are_plain_openai_without_langfuse(monkeypatch):
    monkeypatch.setattr(settings, "openrouter_api_key", "sk-test")  # sin clave, OpenAI() falla
    assert type(llm.openai_client()) is openai.OpenAI
    assert type(llm.async_openai_client()) is openai.AsyncOpenAI


def test_clients_come_from_langfuse_openai_when_configured(monkeypatch):
    class FakeSync:
        def __init__(self, **kw):
            self.kw = kw

    class FakeAsync(FakeSync):
        pass

    fake_module = SimpleNamespace(OpenAI=FakeSync, AsyncOpenAI=FakeAsync)
    monkeypatch.setitem(sys.modules, "langfuse.openai", fake_module)
    monkeypatch.setattr(settings, "langfuse_public_key", "pk")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk")

    sync, async_ = llm.openai_client(), llm.async_openai_client()
    assert type(sync) is FakeSync and type(async_) is FakeAsync
    assert sync.kw == settings.openai_client_kwargs
