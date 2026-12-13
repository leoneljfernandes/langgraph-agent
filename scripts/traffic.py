"""Genera tráfico real contra el agente para ver datos en los dashboards de Grafana.

Manda las preguntas de tests/golden_queries.json, en ronda, a POST /api/ask/stream,
consume el SSE hasta `done` (o `error`) e imprime la ruta y el trace_id de cada una.

    uv run python scripts/traffic.py --n 20 --base-url http://localhost:8000

Cada pregunta es una corrida completa del agente: consume tokens del LLM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import cycle, islice
from pathlib import Path

import httpx

GOLDEN = Path(__file__).resolve().parent.parent / "tests" / "golden_queries.json"


QUESTION_MIN, QUESTION_MAX = 10, 2000  # AskRequest.question en backend/main.py


def load_questions(path: Path = GOLDEN) -> list[str]:
    """Preguntas del golden set que el endpoint acepta (las demás darían 422)."""
    questions = [item["question"] for item in json.loads(Path(path).read_text())]
    return [q for q in questions if QUESTION_MIN <= len(q) <= QUESTION_MAX]


def ask(client: httpx.Client, question: str) -> dict:
    """Una pregunta por el endpoint SSE; devuelve ruta, trace_id y error (si hubo)."""
    result = {"route": None, "trace_id": None, "error": None}
    event = None
    with client.stream(
        "POST",
        "/api/ask/stream",
        json={"question": question, "session_id": None},
        headers={"Accept": "text/event-stream"},
    ) as response:
        if response.status_code != 200:
            response.read()
            result["error"] = f"HTTP {response.status_code}: {response.text[:200]}"
            return result
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:") and event in ("done", "error"):
                data = json.loads(line[len("data:"):])
                if event == "done":
                    result["route"] = data.get("route")
                    result["trace_id"] = data.get("trace_id")
                else:
                    result["error"] = data.get("message", "error sin mensaje")
                return result
    result["error"] = "el stream terminó sin evento done"
    return result


def run(client: httpx.Client, questions: list[str], n: int) -> None:
    for i, question in enumerate(islice(cycle(questions), n), start=1):
        started = time.perf_counter()
        try:
            result = ask(client, question)
        except httpx.HTTPError as exc:
            result = {"route": None, "trace_id": None, "error": f"{type(exc).__name__}: {exc}"}
        elapsed = time.perf_counter() - started
        if result["error"]:
            outcome = f"error: {result['error']}"
        else:
            # route null en `done` = el input guard bloqueó la pregunta
            outcome = f"ruta={result['route'] or 'bloqueada'} trace_id={result['trace_id'] or '-'}"
        print(f"[{i}/{n}] {elapsed:5.1f}s {outcome} | {question[:60]}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20, help="cantidad de preguntas (default 20)")
    parser.add_argument("--base-url", default="http://localhost:8000", help="URL del backend")
    parser.add_argument("--timeout", type=float, default=120.0, help="segundos por pregunta")
    args = parser.parse_args(argv)

    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        run(client, load_questions(), args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
