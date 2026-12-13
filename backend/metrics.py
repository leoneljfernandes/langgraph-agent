"""Métricas Prometheus: HTTP (RED) y consumo de tokens del LLM.

Los nombres coinciden con los que usan infra/monitoring/prometheus/alerts.yml y el
dashboard de Grafana: http_requests_total{status="500"}, http_request_duration_seconds,
http_requests_active y llm_token_usage_total.
"""

from __future__ import annotations

from fastapi import FastAPI
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator, metrics

LLM_TOKENS = Counter(
    "llm_token_usage_total",
    "Tokens consumidos en llamadas al LLM",
    ["node", "type"],  # type: prompt | completion
)

# Las respuestas SSE duran segundos: los buckets por defecto (≤1 s) no permitirían
# calcular el P95 ni la alerta de latencia > 5 s.
_LATENCY_BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 20, 30, 60)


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
