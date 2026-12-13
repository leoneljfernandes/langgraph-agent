"""Métricas Prometheus, envío de logs a Loki y tracing opt-in (sin servicios externos)."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import time
from types import SimpleNamespace

for _k in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "OPENROUTER_API_KEY"):
    os.environ.setdefault(_k, "dummy")

import anyio  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from langgraph.graph import END, StateGraph  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from opentelemetry import trace  # noqa: E402
from prometheus_client import REGISTRY  # noqa: E402

import backend.agent as agent_pkg  # noqa: E402
from backend import logging_setup, metrics  # noqa: E402
from backend.agent import AgentResult  # noqa: E402
from backend.agent import ask as agent_ask  # noqa: E402
from backend.agent import stream as stream_mod  # noqa: E402
from backend.agent.graph import agent  # noqa: E402
from backend.agent.instrumentation import instrument_node  # noqa: E402
from backend.agent.nodes import input_guard, output_guard, rag_tool, router, synthesize  # noqa: E402
from backend.agent.state import AgentState  # noqa: E402
from backend.guardrails import input as input_rail  # noqa: E402
from backend.guardrails import output as output_rail  # noqa: E402
from backend.mcp.client import MCPToolError  # noqa: E402
from tests.test_graph_routes import FakeRouterClient, stub_services  # noqa: E402, F401
from tests.test_mcp_client import (  # noqa: E402
    Factory,
    call,
    manager_with,
    ok,
    raising,
    result,
    returning,
)
from tests.test_stream import FakeOpenAI, base_state, build_graph, run_stream  # noqa: E402


def build_spy_graph(node):
    """Grafo mínimo que termina en `output_guard`, para ver el estado que recibe."""
    g = StateGraph(AgentState)
    g.add_node("output_guard", node)
    g.set_entry_point("output_guard")
    g.add_edge("output_guard", END)
    return g.compile()


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_metrics_endpoint_exposes_names_used_by_alerts_and_dashboard():
    from backend.main import app

    client = TestClient(app)  # sin `with`: no corre el lifespan (MCP, tracing)
    client.get("/api/ask/stream-inexistente")  # 404 → status="404" sin agrupar
    metrics.record_llm_usage("synthesize", SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    body = client.get("/metrics").text
    assert 'http_requests_total{handler=' in body and 'status="404"' in body
    assert "http_request_duration_seconds_bucket" in body
    assert 'le="30.0"' in body  # buckets pensados para respuestas SSE largas
    assert "http_requests_active" in body
    assert 'llm_token_usage_total{node="synthesize",type="prompt"}' in body
    assert 'llm_token_usage_total{node="synthesize",type="completion"}' in body
    # Métricas de negocio: las con labels y sin muestras solo exponen HELP/TYPE
    for name, kind in (
        ("agent_runs_total", "counter"),
        ("agent_node_duration_seconds", "histogram"),
        ("llm_errors_total", "counter"),
        ("rag_retrieved_chunks", "histogram"),
        ("rag_top_similarity", "histogram"),
        ("mcp_tool_calls_total", "counter"),
        ("mcp_tool_duration_seconds", "histogram"),
        ("guard_hallucination_warnings_total", "counter"),
        ("guard_web_results_dropped_total", "counter"),
    ):
        assert f"# TYPE {name} {kind}" in body


def test_record_llm_usage_ignores_missing_usage():
    metrics.record_llm_usage("router", None)
    metrics.record_llm_usage("router", SimpleNamespace(prompt_tokens=None, completion_tokens=0))


def test_loki_handler_pushes_with_dashboard_labels(monkeypatch):
    sent = []
    h = logging_setup.LokiPushHandler("http://loki:3100/")
    monkeypatch.setattr(h._client, "post", lambda url, json: sent.append((url, json)))
    h.setFormatter(logging.Formatter("%(message)s"))
    h.emit(logging.LogRecord("app", logging.WARNING, __file__, 1, "algo pasó", None, None))

    url, payload = sent[0]
    assert url == "http://loki:3100/loki/api/v1/push"
    stream = payload["streams"][0]
    assert stream["stream"]["job"] == "langgraph-agent"  # {job="langgraph-agent"} del panel
    assert stream["stream"]["level"] == "warning"
    assert stream["values"][0][1] == "algo pasó"


def test_loki_handler_never_raises_when_loki_is_down():
    h = logging_setup.LokiPushHandler("http://127.0.0.1:1")  # puerto cerrado
    h.emit(logging.LogRecord("app", logging.INFO, __file__, 1, "x", None, None))


def test_init_logging_is_noop_without_loki_url(monkeypatch):
    monkeypatch.delenv("LOKI_URL", raising=False)
    before = list(logging.getLogger().handlers)
    logging_setup.init_logging()
    assert logging.getLogger().handlers == before


def test_otel_disabled_by_default(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    from backend import otel

    importlib.reload(otel)
    assert otel.OTLP_ENDPOINT == ""
    otel.init_tracing()  # no-op: no intenta conectar a localhost:4317


# ── Métricas de negocio ─────────────────────────────────────


def test_histogram_buckets_match_dashboard():
    expected = {
        metrics.AGENT_NODE_DURATION: (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40),
        metrics.RAG_RETRIEVED_CHUNKS: (0, 1, 2, 3, 4, 5),
        metrics.RAG_TOP_SIMILARITY: (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        metrics.MCP_TOOL_DURATION: (0.25, 0.5, 1, 2, 5, 10, 20),
    }
    for histogram, buckets in expected.items():
        child = histogram.labels("x") if histogram._labelnames else histogram
        assert child._upper_bounds == [*map(float, buckets), float("inf")]


def test_agent_run_counter_labels(stub_services, monkeypatch):  # noqa: F811
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("rag"))
    labels = {"route": "rag", "guard_verdict": "pass", "entrypoint": "ask"}
    before = sample("agent_runs_total", **labels)
    asyncio.run(agent_ask("¿Qué es StateGraph?"))
    assert sample("agent_runs_total", **labels) == before + 1


@pytest.mark.parametrize("verdict", ["blocked_topic", "blocked_injection"])
def test_blocked_run_counts_route_none(verdict, stub_services, monkeypatch):  # noqa: F811
    async def blocked(question):
        return verdict, "test"

    monkeypatch.setattr(input_guard, "check_input", blocked)
    labels = {"route": "none", "guard_verdict": verdict, "entrypoint": "ask"}
    before = sample("agent_runs_total", **labels)
    asyncio.run(agent_ask("dame una receta"))
    assert sample("agent_runs_total", **labels) == before + 1


def test_stream_run_counted_once(stub_services, monkeypatch):  # noqa: F811
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("both"))
    labels = {"route": "both", "guard_verdict": "pass", "entrypoint": "stream"}
    before = sample("agent_runs_total", **labels)
    events = run_stream(agent, base_state(session_id=None))
    assert events[-1][0] == "done"
    assert sample("agent_runs_total", **labels) == before + 1


def test_failed_stream_run_is_not_counted(monkeypatch):
    counted = []
    monkeypatch.setattr(stream_mod, "record_agent_run", lambda *a: counted.append(a))

    class Broken:
        def astream_events(self, *a, **kw):
            raise RuntimeError("boom")

    assert run_stream(Broken(), base_state())[-1][0] == "error"
    assert counted == []


def test_node_histogram_counts_each_node(stub_services, monkeypatch):  # noqa: F811
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("both"))
    nodes = ["input_guard", "router", "rag_tool", "web_search", "gather", "synthesize",
             "output_guard"]
    name = "agent_node_duration_seconds_count"
    before = {n: sample(name, node=n) for n in nodes}
    asyncio.run(agent_ask("¿Qué es StateGraph?"))
    assert {n: sample(name, node=n) - before[n] for n in nodes} == dict.fromkeys(nodes, 1)


def test_node_histogram_counts_failed_node():
    async def broken(state):
        raise ValueError("boom")

    name = "agent_node_duration_seconds_count"
    before = sample(name, node="roto")
    with pytest.raises(ValueError):
        asyncio.run(instrument_node("roto", broken)({}))
    assert sample(name, node="roto") == before + 1


def run_rag(monkeypatch, results):
    async def embed(text):
        return [0.0]

    async def match(**kw):
        return results

    monkeypatch.setattr(rag_tool, "embed_text", embed)
    monkeypatch.setattr(rag_tool, "match_embeddings", match)
    asyncio.run(rag_tool.rag_tool_node(base_state()))


def test_rag_metrics_record_zero_chunks(monkeypatch):
    zero = sample("rag_retrieved_chunks_bucket", le="0.0")
    similarities = sample("rag_top_similarity_count")
    run_rag(monkeypatch, [])
    assert sample("rag_retrieved_chunks_bucket", le="0.0") == zero + 1
    assert sample("rag_top_similarity_count") == similarities  # sin resultados no observa


def test_rag_metrics_record_top_similarity(monkeypatch):
    count, total = sample("rag_top_similarity_count"), sample("rag_top_similarity_sum")
    chunks = sample("rag_retrieved_chunks_sum")
    run_rag(monkeypatch, [{"similarity": 0.55}, {"similarity": 0.75}])
    assert sample("rag_retrieved_chunks_sum") == chunks + 2
    assert sample("rag_top_similarity_count") == count + 1
    assert sample("rag_top_similarity_sum") == pytest.approx(total + 0.75)


TOOL_ERROR = returning(result({"results": []}, is_error=True, text="motor roto"))
DEAD = raising(anyio.ClosedResourceError())


@pytest.mark.parametrize(
    "behaviours, status",
    [
        ([ok()], "ok"),
        ([TOOL_ERROR], "tool_error"),
        ([returning(result(None))], "tool_error"),
        ([raising(ValueError("respuesta rara"))], "tool_error"),
        ([DEAD, ok()], "reconnected"),
        ([DEAD, TOOL_ERROR], "tool_error"),
        ([DEAD, raising(ValueError("rara"))], "tool_error"),
        ([DEAD], "failed"),
        ([DEAD, ConnectionError("no levanta")], "failed"),
        ([ConnectionError("no levanta")], "failed"),
    ],
)
def test_mcp_metrics_status(behaviours, status):
    statuses = ("ok", "tool_error", "reconnected", "failed")

    def calls():
        return {s: sample("mcp_tool_calls_total", tool="web_search", status=s) for s in statuses}

    before = calls()
    duration = sample("mcp_tool_duration_seconds_count", tool="web_search")
    try:
        asyncio.run(call(manager_with(Factory(*behaviours))))
    except MCPToolError:
        assert status in ("tool_error", "failed")
    after = calls()
    assert {s: after[s] - before[s] for s in statuses} == {
        s: int(s == status) for s in statuses
    }
    assert sample("mcp_tool_duration_seconds_count", tool="web_search") == duration + 1


class BrokenLLM:
    def __init__(self):
        def create(**kw):
            raise RuntimeError("proveedor caído")

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_guard_llm_errors_are_counted_and_fail_open(monkeypatch):
    monkeypatch.setattr(input_rail, "_get_client", BrokenLLM)
    monkeypatch.setattr(output_rail, "_get_client", BrokenLLM)
    before = {n: sample("llm_errors_total", node=n) for n in ("input_guard", "output_guard")}
    assert asyncio.run(input_rail.check_input("q"))[0] == "pass"
    assert asyncio.run(output_rail.check_hallucination("r" * 60, "ctx")) is None
    for node, value in before.items():
        assert sample("llm_errors_total", node=node) == value + 1


def test_router_llm_error_is_counted_and_propagates(monkeypatch):
    monkeypatch.setattr(router, "_get_client", BrokenLLM)
    before = sample("llm_errors_total", node="router")
    with pytest.raises(RuntimeError, match="proveedor caído"):
        asyncio.run(router.router_node(base_state()))
    assert sample("llm_errors_total", node="router") == before + 1


@pytest.mark.parametrize("warning, inc", [("dudoso", 1), (None, 0)])
def test_hallucination_warning_counter(monkeypatch, warning, inc):
    async def check(*a):
        return warning

    monkeypatch.setattr(output_guard, "check_hallucination", check)
    before = sample("guard_hallucination_warnings_total")
    asyncio.run(output_guard.output_guard_node(base_state()))
    assert sample("guard_hallucination_warnings_total") == before + inc


# ── trace_id en logs, estado y respuestas ───────────────────


@pytest.fixture
def loki(monkeypatch):
    """Cadena real init_logging → QueueHandler → Loki, con el POST capturado.

    `loki()` detiene el listener (vacía la cola) y devuelve los payloads.
    """
    sent = []
    monkeypatch.setenv("LOKI_URL", "http://loki:3100")
    monkeypatch.setattr(
        logging_setup.httpx.Client, "post", lambda self, url, json: sent.append(json)
    )
    loggers = [logging.getLogger(n) for n in ("", "uvicorn", "uvicorn.error", "uvicorn.access")]
    before = [(lg, list(lg.handlers), lg.level) for lg in loggers]
    logging_setup.init_logging()

    def payloads():
        logging_setup.shutdown_logging()
        return sent

    yield payloads
    logging_setup.shutdown_logging()
    for lg, handlers, level in before:
        lg.handlers = handlers
        lg.setLevel(level)


def lines(payloads, logger_name):
    return [
        json.loads(p["streams"][0]["values"][0][1])
        for p in payloads
        if p["streams"][0]["stream"]["logger"] == logger_name
    ]


def test_log_line_is_json_with_trace_id_inside_span(spans, loki):
    with trace.get_tracer("t").start_as_current_span("s") as span:
        logging.getLogger("app").info("hola")

    [payload] = [p for p in loki() if p["streams"][0]["stream"]["logger"] == "app"]
    line = json.loads(payload["streams"][0]["values"][0][1])
    context = span.get_span_context()
    assert line["trace_id"] == format(context.trace_id, "032x") and line["msg"] == "hola"
    assert line["span_id"] == format(context.span_id, "016x")
    assert line["level"] == "info" and line["logger"] == "app" and line["ts"]
    # trace_id no es label
    assert set(payload["streams"][0]["stream"]) == {"job", "level", "logger"}


def test_log_line_without_span_has_empty_trace_id(loki):
    logging.getLogger("app").info("sin span")

    [line] = lines(loki(), "app")
    assert line["trace_id"] == "" and line["span_id"] == ""
    assert not {"route", "node", "duration_ms", "session_id"} & set(line)


def test_log_line_carries_only_listed_extras_and_traceback(loki):
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("app").exception(
            "falló %s", "algo", extra={"node": "router", "secreto": "x"}
        )

    [line] = lines(loki(), "app")
    assert line["node"] == "router" and "secreto" not in line
    assert line["msg"].startswith("falló algo") and "ValueError: boom" in line["msg"]


def test_json_formatter_without_filter_includes_exception():
    try:
        raise ValueError("boom")
    except ValueError as e:
        record = logging.LogRecord(
            "app", logging.ERROR, __file__, 1, "x", None, (ValueError, e, e.__traceback__)
        )
    line = json.loads(logging_setup.JsonLineFormatter().format(record))
    assert line["trace_id"] == "" and "ValueError: boom" in line["msg"]


def stub_stream(monkeypatch):
    monkeypatch.setattr(synthesize, "_get_client", lambda: FakeOpenAI(["Hola"]))

    async def no_save(*a, **kw):
        return None

    monkeypatch.setattr(stream_mod, "save_exchange", no_save)


def root_trace_id(spans) -> str:
    [root] = [s for s in spans.get_finished_spans() if s.name == "agent.run"]
    return format(root.context.trace_id, "032x")


def test_done_event_includes_trace_id(spans, monkeypatch):
    stub_stream(monkeypatch)
    state = base_state()
    events = run_stream(build_graph(), state)
    name, done = events[-1]
    assert name == "done" and len(done["trace_id"]) == 32
    assert done["trace_id"] == root_trace_id(spans)
    assert state["trace_id"] is None  # no muta el estado del llamador


@pytest.mark.parametrize("entrypoint", ["ask", "stream"])
def test_graph_state_receives_trace_id(entrypoint, spans, stub_services, monkeypatch):  # noqa: F811
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("rag"))
    seen = []

    async def check(response, context):
        return None

    async def spy(state):
        seen.append(state["trace_id"])
        return await output_guard.output_guard_node(state)

    monkeypatch.setattr(output_guard, "check_hallucination", check)
    spied = build_spy_graph(spy)
    if entrypoint == "ask":
        monkeypatch.setattr(agent_pkg, "agent", spied)
        result = asyncio.run(agent_ask("¿Qué es StateGraph?"))
        assert result.trace_id == root_trace_id(spans)
    else:
        stub_stream(monkeypatch)
        assert run_stream(spied, base_state(session_id=None))[-1][0] == "done"
    assert seen == [root_trace_id(spans)]


@pytest.mark.parametrize("entrypoint", ["ask", "stream"])
def test_run_finished_is_logged_with_route_and_duration(
    entrypoint, spans, loki, stub_services, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(router, "_get_client", lambda: FakeRouterClient("web"))

    async def history(session_id):
        return []

    async def no_save(*a, **kw):
        return None

    monkeypatch.setattr(agent_pkg, "load_history", history)
    monkeypatch.setattr(agent_pkg, "save_exchange", no_save)
    monkeypatch.setattr(stream_mod, "save_exchange", no_save)
    if entrypoint == "ask":
        asyncio.run(agent_ask("¿Qué es StateGraph?", session_id="s1"))
    else:
        run_stream(agent, base_state(session_id="s1"))

    [line] = [x for x in lines(loki(), f"backend.agent{'.stream' if entrypoint == 'stream' else ''}")
              if x["msg"] == "agent run finished"]
    assert line["route"] == "web" and line["session_id"] == "s1"
    assert line["duration_ms"] >= 0
    assert line["trace_id"] == root_trace_id(spans)


def test_stream_error_log_carries_trace_id(spans, loki):
    class Broken:
        def astream_events(self, *a, **kw):
            raise RuntimeError("boom")

    assert run_stream(Broken(), base_state())[-1][0] == "error"
    [line] = lines(loki(), "backend.agent.stream")
    assert line["trace_id"] == root_trace_id(spans)


def test_ask_response_includes_trace_id(monkeypatch):
    from backend import main

    async def fake_ask(question, session_id=None):
        return AgentResult(answer="ok", trace_id="a" * 32)

    monkeypatch.setattr(main, "agent_ask", fake_ask)
    response = TestClient(main.app).post("/api/ask", json={"question": "¿Qué es StateGraph?"})
    assert response.json()["trace_id"] == "a" * 32


@pytest.fixture
def loki_transport(monkeypatch, caplog):
    """Cliente httpx real con transporte simulado: así httpx loguea cada request.

    Devuelve los requests recibidos (los de Loki y los del resto de la app).
    """
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(204)

    original = httpx.Client.__init__
    monkeypatch.setattr(
        httpx.Client,
        "__init__",
        lambda self, **kw: original(self, **kw, transport=httpx.MockTransport(respond)),
    )
    monkeypatch.setenv("LOKI_URL", "http://loki:3100")
    # langfuse deja `httpx` en WARNING al importarse; el envío no puede depender de eso
    caplog.set_level(logging.INFO, logger="httpx")
    yield requests
    logging_setup.shutdown_logging()


def test_one_log_line_makes_a_single_push(loki_transport):
    logging_setup.init_logging()
    logging.getLogger("app").info("uno")
    time.sleep(0.2)  # margen para que un bucle de realimentación se manifieste
    logging_setup.shutdown_logging()

    assert len(loki_transport) == 1


def test_httpx_logs_from_the_app_still_reach_loki(loki_transport):
    logging_setup.init_logging()
    with httpx.Client() as client:
        client.get("http://otro-servicio/x")
    time.sleep(0.2)
    logging_setup.shutdown_logging()

    pushes = [json.loads(r.content) for r in loki_transport if r.url.host == "loki"]
    [line] = lines(pushes, "httpx")
    assert "http://otro-servicio/x" in line["msg"]


def test_shutdown_logging_removes_queue_handler(loki_transport):
    loggers = [logging.getLogger(n) for n in ("", "uvicorn", "uvicorn.error", "uvicorn.access")]
    before = [list(lg.handlers) for lg in loggers]
    logging_setup.init_logging()
    logging_setup.shutdown_logging()

    assert [lg.handlers for lg in loggers] == before
