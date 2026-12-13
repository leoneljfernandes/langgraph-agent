"""scripts/traffic.py: tráfico real contra /api/ask/stream (aquí con transporte simulado)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("traffic", ROOT / "scripts" / "traffic.py")
traffic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(traffic)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def fake_backend(requests: list, route="rag", trace_id="a" * 32):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        body = (
            sse("node_start", {"node": "router", "label": "Router"})
            + sse("token", {"text": "hola"})
            + sse("done", {"response": "hola", "route": route, "trace_id": trace_id})
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    return httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))


def test_golden_questions_are_loaded():
    questions = traffic.load_questions(ROOT / "tests" / "golden_queries.json")
    assert len(questions) > 5
    assert all(isinstance(q, str) and len(q) >= 10 for q in questions)


def test_ask_reads_the_stream_until_done():
    sent = []
    with fake_backend(sent) as client:
        result = traffic.ask(client, "¿Qué es StateGraph en LangGraph?")

    assert sent == [{"question": "¿Qué es StateGraph en LangGraph?", "session_id": None}]
    assert result == {"route": "rag", "trace_id": "a" * 32, "error": None}


def test_ask_reports_stream_error():
    def handler(request):
        return httpx.Response(200, text=sse("error", {"message": "falló"}))

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = traffic.ask(client, "una pregunta cualquiera")

    assert result == {"route": None, "trace_id": None, "error": "falló"}


def test_run_cycles_questions_and_prints_route_and_trace(capsys):
    sent = []
    with fake_backend(sent, route=None) as client:
        traffic.run(client, ["pregunta uno larga", "pregunta dos larga"], n=3)

    assert [r["question"] for r in sent] == [
        "pregunta uno larga",
        "pregunta dos larga",
        "pregunta uno larga",
    ]
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 3
    # route null = el input guard bloqueó la pregunta
    assert "bloqueada" in out[0] and "a" * 32 in out[0]
