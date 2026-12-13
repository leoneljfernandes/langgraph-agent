"""Modo interactivo `ask` de la CLI, con el agente simulado."""

from __future__ import annotations

import backend.agent
import backend.tracing
from backend import cli
from backend.agent import AgentResult


def test_ask_prints_web_citations_without_similarity(monkeypatch, capsys):
    async def fake_ask(question, session_id=None):
        return AgentResult(answer="A [1][2]", route="both", citations=[
            {"index": 1, "title": "Docs", "similarity": 0.812},
            {"index": 2, "title": "Blog", "similarity": None, "kind": "web"},
        ])

    questions = iter(["¿Qué es StateGraph?", "salir"])
    monkeypatch.setattr(backend.agent, "ask", fake_ask)
    monkeypatch.setattr(backend.tracing, "init_telemetry", lambda: None)
    monkeypatch.setattr("builtins.input", lambda *_: next(questions))

    cli._ask()

    out = capsys.readouterr().out
    assert "[1] Docs (sim: 0.81)" in out
    assert "[2] Blog (web)" in out
