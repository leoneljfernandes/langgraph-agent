"""Ingesta idempotente (sin red ni claves)."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import cli, ingest, supabase_client
from backend.config import settings

run = asyncio.run

URL = "https://example.com/docs/page.md"
SOURCE = {"id": "demo", "title": "Demo", "source_type": "api_doc", "pages": [URL]}


class FakeStore:
    """Tabla en memoria indexada por source_url."""

    def __init__(self):
        self.docs: dict[str, dict] = {}
        self.chunks: dict[str, list[dict]] = {}
        self.last_chunk_count = 0

    async def get_document_hash(self, source_url):
        doc = self.docs.get(source_url)
        return doc["content_hash"] if doc else None

    async def replace_document(self, *, source_url, chunks, **fields):
        self.docs[source_url] = fields
        self.chunks[source_url] = chunks
        self.last_chunk_count = len(chunks)
        return "doc-id"


class FakeEmbed:
    def __init__(self):
        self.calls = 0

    async def __call__(self, texts):
        self.calls += 1
        return [[float(len(t))] for t in texts]


@pytest.fixture
def page(monkeypatch):
    """Página remota simulada: `text` es su contenido, `error` la hace fallar."""
    state = SimpleNamespace(text="# Overview\n\n" + "contenido inicial " * 200, error=None)

    async def fetch(url):
        if state.error:
            raise state.error
        return state.text

    monkeypatch.setattr(ingest, "fetch_page", fetch)
    return state


@pytest.fixture
def fake_embed(monkeypatch):
    fake = FakeEmbed()
    monkeypatch.setattr(ingest, "embed_batch", fake)
    return fake


@pytest.fixture
def fake_store(monkeypatch, page, fake_embed):
    store = FakeStore()
    monkeypatch.setattr(ingest, "get_document_hash", store.get_document_hash)
    monkeypatch.setattr(ingest, "replace_document", store.replace_document)
    return store


def test_reingest_replaces_instead_of_duplicating(fake_store, page):
    run(ingest.ingest_source(SOURCE))
    page.text = "otro texto " * 200
    run(ingest.ingest_source(SOURCE))
    assert len(fake_store.docs) == 1
    assert len(fake_store.chunks[URL]) == fake_store.last_chunk_count
    assert fake_store.chunks[URL][0]["content"].startswith("otro texto")


def test_document_and_chunk_fields(fake_store, page):
    total = run(ingest.ingest_source(SOURCE))
    chunks = fake_store.chunks[URL]
    assert total == len(chunks) > 1
    assert [c["chunk_index"] for c in chunks] == list(range(total))
    assert all(c["embedding"] == [float(len(c["content"]))] for c in chunks)
    assert fake_store.docs[URL] == {
        "title": "Demo",
        "source_type": "api_doc",
        "metadata": {"source_id": "demo", "page_url": URL},
        "content_hash": hashlib.sha256(page.text.encode()).hexdigest(),
    }


def test_unchanged_page_is_skipped(fake_store, fake_embed, capsys):
    run(ingest.ingest_source(SOURCE))
    assert run(ingest.ingest_source(SOURCE)) == 0
    assert fake_embed.calls == 1
    assert "sin cambios, salteando" in capsys.readouterr().out


def test_force_reembeds_unchanged_page(fake_store, fake_embed):
    run(ingest.ingest_source(SOURCE))
    run(ingest.ingest_source(SOURCE, force=True))
    assert fake_embed.calls == 2


def test_failed_fetch_keeps_existing_document(fake_store, page):
    run(ingest.ingest_source(SOURCE))
    page.error = RuntimeError("503")
    run(ingest.ingest_source(SOURCE))
    assert fake_store.chunks[URL]


def test_ingest_uses_settings_chunk_params(monkeypatch, fake_store):
    captured = {}

    def split(text, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(ingest, "split_markdown", split)
    run(ingest.ingest_source(SOURCE))
    assert captured == {"chunk_size": settings.chunk_size, "overlap": settings.chunk_overlap}


def test_chunk_metadata_includes_headings(fake_store):
    run(ingest.ingest_source(SOURCE))
    assert fake_store.chunks[URL][0]["metadata"] == {
        "source_id": "demo",
        "page_url": URL,
        "headings": "Overview",
    }


def test_ingest_all_forwards_force(monkeypatch, fake_store, fake_embed):
    monkeypatch.setattr(ingest, "DOC_SOURCES", [SOURCE])
    run(ingest.ingest_all())
    run(ingest.ingest_all(force=True))
    assert fake_embed.calls == 2


# ── Cliente Supabase ─────────────────────────────────────────


class FakeSupabase:
    def __init__(self, data):
        self.data = data
        self.log: list[tuple] = []

    def __getattr__(self, name):
        def method(*args):
            self.log.append((name, *args))
            return self

        return method

    def execute(self):
        return SimpleNamespace(data=self.data)


def test_replace_document_calls_rpc(monkeypatch):
    client = FakeSupabase("uuid-1")
    monkeypatch.setattr(supabase_client, "get_supabase", lambda: client)
    chunks = [{"chunk_index": 0, "content": "c", "embedding": [0.1], "metadata": {}}]

    doc_id = run(
        supabase_client.replace_document(
            title="T",
            source_url=URL,
            source_type="api_doc",
            metadata={"a": 1},
            content_hash="h",
            chunks=chunks,
        )
    )

    assert doc_id == "uuid-1"
    assert client.log == [
        (
            "rpc",
            "replace_document",
            {
                "p_title": "T",
                "p_source_url": URL,
                "p_source_type": "api_doc",
                "p_metadata": {"a": 1},
                "p_content_hash": "h",
                "p_chunks": chunks,
            },
        )
    ]


@pytest.mark.parametrize(
    "data, expected",
    [([], None), ([{"content_hash": None}], None), ([{"content_hash": "h"}], "h")],
)
def test_get_document_hash(monkeypatch, data, expected):
    client = FakeSupabase(data)
    monkeypatch.setattr(supabase_client, "get_supabase", lambda: client)
    assert run(supabase_client.get_document_hash(URL)) == expected
    assert ("eq", "source_url", URL) in client.log


# ── CLI ──────────────────────────────────────────────────────


@pytest.mark.parametrize("argv, force", [(["ingest"], False), (["ingest", "--force"], True)])
def test_cli_ingest_force_flag(monkeypatch, argv, force):
    seen = []

    async def ingest_all(force=False):
        seen.append(force)

    monkeypatch.setattr(ingest, "ingest_all", ingest_all)
    monkeypatch.setattr("sys.argv", ["langgraph-agent", *argv])
    cli.main()
    assert seen == [force]


def test_cli_schema_prints_all_migrations_in_order(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)  # no depende del directorio actual
    monkeypatch.setattr("sys.argv", ["langgraph-agent", "schema"])
    cli.main()
    out = capsys.readouterr().out
    migrations = sorted(
        (Path(__file__).parent.parent / "supabase" / "migrations").glob("*.sql")
    )
    assert len(migrations) == 3
    positions = [out.index(m.read_text()) for m in migrations]
    assert positions == sorted(positions)
