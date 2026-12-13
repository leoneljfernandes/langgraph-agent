"""scripts/generate_golden_candidates.py, con Supabase y juez simulados."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

from backend.config import settings
from backend.ingest import DOC_SOURCES

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "generate_golden_candidates", ROOT / "scripts" / "generate_golden_candidates.py"
)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

PAGE_A = DOC_SOURCES[0]["pages"][0]
PAGE_B = DOC_SOURCES[1]["pages"][0]


class FakeTable:
    def __init__(self, rows):
        self.rows = rows

    def select(self, columns):
        return self

    def eq(self, column, value):
        return FakeTable([r for r in self.rows if r[column] == value])

    def execute(self):
        return SimpleNamespace(data=self.rows)


def fake_supabase():
    tables = {
        "documents": [
            {"id": 1, "source_url": PAGE_A},
            {"id": 2, "source_url": PAGE_B},
            {"id": 3, "source_url": "https://fuera.de/doc-sources"},
        ],
        "embeddings": [{"document_id": d, "content": f"chunk {d}-{i}"}
                       for d, n in ((1, 5), (2, 1), (3, 2)) for i in range(n)],
    }
    return SimpleNamespace(table=lambda name: FakeTable(tables[name]))


def fake_judge(replies: list, calls: list):
    def create(**kwargs):
        calls.append(kwargs)
        reply = replies.pop(0) if replies else '{"question": "¿Qué?", "ground_truth": "Esto."}'
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_candidates_shape_and_sampling():
    calls = []
    out = gen.generate_candidates(fake_supabase(), fake_judge([], calls), 2, random.Random(0))
    # 2 chunks de la página A, el único de B y nada de la que no está en DOC_SOURCES
    assert [c["expected_sources"] for c in out] == [[PAGE_A], [PAGE_A], [PAGE_B]]
    assert len({c["id"] for c in out}) == 3
    assert out[0] == {
        "id": f"gen-{DOC_SOURCES[0]['id']}-001",
        "category": "rag",
        "question": "¿Qué?",
        "expected_route": "rag",
        "expected_guard": "pass",
        "min_chunks": 1,
        "ground_truth": "Esto.",
        "expected_sources": [PAGE_A],
        "notes": "generado, revisar",
    }
    assert all(c["model"] == settings.eval_judge_model for c in calls)
    assert "chunk 1-" in calls[0]["messages"][-1]["content"]


def test_bad_judge_replies_are_skipped():
    replies = [
        "no es JSON",
        RuntimeError("429"),
        '```json\n{"question": "¿Sirve?", "ground_truth": "Sí."}\n```',
    ]
    out = gen.generate_candidates(fake_supabase(), fake_judge(replies, []), 2, random.Random(0))
    assert [c["question"] for c in out] == ["¿Sirve?"]


def test_incomplete_json_is_skipped():
    replies = ['{"question": "¿Y la respuesta?"}', '{"question": "", "ground_truth": "x"}', "[1]"]
    assert gen.generate_candidates(fake_supabase(), fake_judge(replies, []), 2, random.Random(0)) == []


def test_main_writes_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "get_supabase", fake_supabase)
    monkeypatch.setattr(gen, "openai_client", lambda: fake_judge([], []))
    out = tmp_path / "candidates.json"
    gen.main(["--per-page", "1", "--out", str(out)])
    assert len(json.loads(out.read_text())) == 2
