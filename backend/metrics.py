"""Métricas Prometheus: HTTP (RED), consumo de tokens del LLM y negocio del agente.

Los nombres coinciden con los que usan infra/monitoring/prometheus/alerts.yml y el
dashboard de Grafana: http_requests_total{status="500"}, http_request_duration_seconds,
http_requests_active, llm_token_usage_total y las métricas del agente (runs, latencia
por nodo, retrieval, MCP y guardrails).

Las labels son siempre de cardinalidad acotada: nunca sesión, traza ni pregunta.
"""

from __future__ import annotations

from fastapi import FastAPI
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator, metrics

LLM_TOKENS = Counter(
    "llm_token_usage_total",
    "Tokens consumidos en llamadas al LLM",
    ["node", "type"],  # type: prompt | completion
)

# Las respuestas SSE duran segundos: los buckets por defecto (≤1 s) no permitirían
# calcular el P95 ni la alerta de latencia > 5 s.
_LATENCY_BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 20, 30, 60)


# ── Negocio del agente ──────────────────────────────────────
AGENT_RUNS = Counter(
    "agent_runs_total",
    "Corridas del agente terminadas",
    ["route", "guard_verdict", "entrypoint"],
)
AGENT_NODE_DURATION = Histogram(
    "agent_node_duration_seconds",
    "Duración de cada nodo del grafo",
    ["node"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40),
)
LLM_ERRORS = Counter("llm_errors_total", "Llamadas al LLM que fallaron", ["node"])
RAG_RETRIEVED_CHUNKS = Histogram(
    "rag_retrieved_chunks",
    "Chunks devueltos por la búsqueda vectorial",
    buckets=(0, 1, 2, 3, 4, 5),
)
RAG_TOP_SIMILARITY = Histogram(
    "rag_top_similarity",
    "Similitud del mejor chunk (solo si hubo resultados)",
    buckets=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
MCP_TOOL_CALLS = Counter(
    "mcp_tool_calls_total",
    "Llamadas a herramientas MCP",
    ["tool", "status"],  # status: ok | tool_error | reconnected | failed
)
MCP_TOOL_DURATION = Histogram(
    "mcp_tool_duration_seconds",
    "Duración de las llamadas MCP, reconexión incluida",
    ["tool"],
    buckets=(0.25, 0.5, 1, 2, 5, 10, 20),
)
HALLUCINATION_WARNINGS = Counter(
    "guard_hallucination_warnings_total",
    "Respuestas marcadas con posible alucinación",
)
WEB_RESULTS_DROPPED = Counter(
    "guard_web_results_dropped_total",
    "Resultados web descartados por el guard",
)


def record_agent_run(state: dict, entrypoint: str) -> None:
    """Cuenta una corrida terminada. Si el input guard bloqueó, no hubo ruta."""
    route = "none" if state.get("guard_blocked") else state.get("route") or "none"
    AGENT_RUNS.labels(
        route=route,
        guard_verdict=state.get("guard_verdict") or "pass",
        entrypoint=entrypoint,
    ).inc()


def record_llm_error(node: str) -> None:
    LLM_ERRORS.labels(node=node).inc()


def record_llm_usage(node: str, usage) -> None:
    """Suma los tokens de un objeto `usage` de OpenAI (puede ser None)."""
    if usage is None:
        return
    for kind, attr in (("prompt", "prompt_tokens"), ("completion", "completion_tokens")):
        n = getattr(usage, attr, 0) or 0
        if n:
            LLM_TOKENS.labels(node=node, type=kind).inc(n)


def setup_metrics(app: FastAPI) -> None:
    """Instrumenta la app y expone GET /metrics."""
    instrumentator = Instrumentator(
        should_group_status_codes=False,  # status="500", no "5xx" (las alertas usan 5..)
        should_instrument_requests_inprogress=True,
        inprogress_name="http_requests_active",
        excluded_handlers=["/metrics", "/health"],
    )
    instrumentator.add(metrics.requests(metric_name="http_requests_total"))
    instrumentator.add(
        metrics.latency(metric_name="http_request_duration_seconds", buckets=_LATENCY_BUCKETS)
    )
    instrumentator.instrument(app).expose(app, include_in_schema=False)
