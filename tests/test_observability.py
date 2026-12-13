"""Métricas Prometheus, envío de logs a Loki y tracing opt-in (sin servicios externos)."""

from __future__ import annotations

import importlib
import logging
import os
from types import SimpleNamespace

for _k in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "OPENROUTER_API_KEY"):
    os.environ.setdefault(_k, "dummy")

from fastapi.testclient import TestClient  # noqa: E402

from backend import logging_setup, metrics  # noqa: E402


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
