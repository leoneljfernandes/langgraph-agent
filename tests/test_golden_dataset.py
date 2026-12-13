"""Forma y tamaño del golden dataset (sin red ni claves)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from backend.ingest import DOC_SOURCES

GOLDEN = json.loads((Path(__file__).resolve().parent / "golden_queries.json").read_text())
PAGES = {page for source in DOC_SOURCES for page in source["pages"]}


def rag_queries(queries: list[dict]) -> list[dict]:
    """Las que miden retrieval. Los casos `edge-*` (saludo, historial) no tienen referencia."""
    return [q for q in queries if q["category"] == "rag" and not q["id"].startswith("edge-")]


@pytest.mark.xfail(
    strict=False,
    reason="Pendiente de la revisión del usuario: generar candidatos con "
    "scripts/generate_golden_candidates.py y aprobar los correctos",
)
def test_rag_meets_size_target():
    assert len(rag_queries(GOLDEN)) >= 30


def test_web_and_blocked_meet_size_targets():
    c = Counter(q["category"] for q in GOLDEN)
    assert c["web"] >= 8 and c["blocked_topic"] >= 6 and c["blocked_injection"] >= 6


def test_rag_queries_point_to_ingested_pages():
    for q in rag_queries(GOLDEN):
        assert q["ground_truth"] and q["expected_sources"], q["id"]
        assert set(q["expected_sources"]) <= PAGES, q["id"]


def test_every_doc_source_is_covered():
    expected = {url for q in rag_queries(GOLDEN) for url in q["expected_sources"]}
    for source in DOC_SOURCES:
        assert expected & set(source["pages"]), source["id"]


def test_ids_unique():
    ids = [q["id"] for q in GOLDEN]
    assert len(ids) == len(set(ids))
