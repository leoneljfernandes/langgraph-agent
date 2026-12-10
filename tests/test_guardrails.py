"""Tests unitarios para guardrails.

Estos tests no requieren API keys porque testean la lógica
de parsing y las funciones auxiliares, no los calls al LLM.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from backend.guardrails.output import ensure_citations


# ── Fixtures ────────────────────────────────────────────────

@pytest.fixture
def golden_queries():
    path = Path(__file__).resolve().parent / "golden_queries.json"
    with open(path) as f:
        return json.load(f)


# ── Tests de estructura del dataset ─────────────────────────

class TestGoldenDataset:
    """Verifica que el golden dataset tenga la estructura correcta."""

    def test_all_queries_have_required_fields(self, golden_queries):
        required = {"id", "category", "question", "expected_route", "expected_guard"}
        for q in golden_queries:
            missing = required - set(q.keys())
            assert not missing, f"Query {q.get('id', '?')} missing: {missing}"

    def test_ids_are_unique(self, golden_queries):
        ids = [q["id"] for q in golden_queries]
        assert len(ids) == len(set(ids)), "IDs duplicados en golden dataset"

    def test_valid_categories(self, golden_queries):
        valid = {"rag", "web", "blocked_topic", "blocked_injection"}
        for q in golden_queries:
            assert q["category"] in valid, (
                f"Query {q['id']}: categoría inválida '{q['category']}'"
            )

    def test_valid_guards(self, golden_queries):
        valid = {"pass", "blocked_topic", "blocked_injection"}
        for q in golden_queries:
            assert q["expected_guard"] in valid, (
                f"Query {q['id']}: guard inválido '{q['expected_guard']}'"
            )


# ── Tests de output guard ───────────────────────────────────

class TestEnsureCitations:
    """Verifica la lógica de ensure_citations sin LLM."""

    def test_adds_citations_when_missing(self):
        response = "StateGraph es un grafo de estados."
        citations = [
            {"index": 1, "title": "LangGraph Docs"},
            {"index": 2, "title": "StateGraph Guide"},
        ]
        chunks = [{"content": "test"}]

        result = ensure_citations(response, citations, chunks)
        assert "[1]" in result or "[2]" in result or "**Fuentes:**" in result

    def test_does_not_add_when_citations_present(self):
        response = "StateGraph es un grafo [1]."
        citations = [{"index": 1, "title": "LangGraph Docs"}]
        chunks = [{"content": "test"}]

        result = ensure_citations(response, citations, chunks)
        # No debe agregar otra sección de fuentes
        assert result.count("**Fuentes:**") == 0

    def test_does_not_add_when_no_chunks(self):
        response = "StateGraph es un grafo de estados."
        citations = []
        chunks = []

        result = ensure_citations(response, citations, chunks)
        assert result == response

    def test_does_not_add_when_no_info_response(self):
        response = "No encontré información sobre esto en la documentación disponible."
        citations = [{"index": 1, "title": "LangGraph Docs"}]
        chunks = [{"content": "test"}]

        result = ensure_citations(response, citations, chunks)
        assert "**Fuentes:**" not in result


# ── Tests de input guard (solo parsing) ─────────────────────

class TestInputGuardParsing:
    """Verifica lógica auxiliar del input guard."""

    def test_blocked_responses_are_defined(self):
        from backend.guardrails.input import BLOCKED_RESPONSES
        assert "blocked_topic" in BLOCKED_RESPONSES
        assert "blocked_injection" in BLOCKED_RESPONSES
        assert len(BLOCKED_RESPONSES["blocked_topic"]) > 20
        assert len(BLOCKED_RESPONSES["blocked_injection"]) > 20


# ── Tests del grafo (sin LLM) ───────────────────────────────

class TestGraphStructure:
    """Verifica que el grafo tenga la estructura esperada."""

    def test_graph_compiles(self):
        from backend.agent.graph import agent
        nodes = list(agent.nodes.keys())
        assert "input_guard" in nodes
        assert "router" in nodes
        assert "rag_tool" in nodes
        assert "web_search" in nodes
        assert "gather" in nodes
        assert "synthesize" in nodes
        assert "output_guard" in nodes

    def test_graph_starts_with_input_guard(self):
        from backend.agent.graph import agent
        nodes = list(agent.nodes.keys())
        # input_guard debe ser el primer nodo después de __start__
        assert nodes[0] == "__start__"
        assert nodes[1] == "input_guard"
