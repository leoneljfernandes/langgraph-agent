"""Endpoint /api/ask sin red: el agente está simulado."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend import main
from backend.agent import AgentResult


def test_ask_answers_guard_blocked_questions(monkeypatch):
    async def blocked(question, session_id=None):
        # El input guard corta antes del router: no hay ruta ni motivo
        return AgentResult(answer="No puedo ayudar con eso.", route=None, route_reason=None)

    monkeypatch.setattr(main, "agent_ask", blocked)
    # Sin `with`: no corre el lifespan (telemetría, logs)
    response = TestClient(main.app).post("/api/ask", json={"question": "pregunta bloqueada"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["route"] is None and body["route_reason"] is None
