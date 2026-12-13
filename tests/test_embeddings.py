"""Embeddings en lotes con cliente async (sin red)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend import embeddings
from backend.embeddings import _batches, embed_batch, embed_text


class FakeAsyncClient:
    """Devuelve `data` desordenada; cada embedding es [largo del input]."""

    def __init__(self, **kwargs):
        self.calls = 0
        self.embeddings = self

    async def create(self, model, input):
        self.calls += 1
        inputs = [input] if isinstance(input, str) else input
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t))])
            for i, t in enumerate(inputs)
        ]
        return SimpleNamespace(data=data[::-1])


@pytest.fixture
def fake(monkeypatch):
    client = FakeAsyncClient()
    monkeypatch.setattr(embeddings, "_get_client", lambda: client)
    return client


def test_batches_respect_input_limit():
    assert [len(b) for b in _batches(["a"] * 250, 96, 10**9)] == [96, 96, 58]


def test_batches_respect_char_limit():
    assert [len(b) for b in _batches(["x" * 40_000] * 5, 96, 100_000)] == [2, 2, 1]


def test_oversized_single_text_gets_its_own_batch():
    assert [len(b) for b in _batches(["x" * 150_000, "y"], 96, 100_000)] == [1, 1]


def test_embed_batch_preserves_order_across_batches(fake):
    out = asyncio.run(embed_batch([str(i) * (i + 1) for i in range(200)]))
    expected = [float(len(str(i) * (i + 1))) for i in range(200)]
    assert [v[0] for v in out] == expected
    assert fake.calls == 3


def test_embed_batch_empty_makes_no_calls(fake):
    assert asyncio.run(embed_batch([])) == []
    assert fake.calls == 0


def test_embed_text_returns_single_vector(fake):
    assert asyncio.run(embed_text("hola")) == [4.0]


def test_client_is_reused_within_a_loop_but_not_across_loops(monkeypatch):
    # La CLI hace un asyncio.run por pregunta: el pool de un loop cerrado no sirve.
    monkeypatch.setattr(embeddings, "async_openai_client", FakeAsyncClient)
    monkeypatch.setattr(embeddings, "_client", None)

    async def two_gets():
        return embeddings._get_client(), embeddings._get_client()

    first, second = asyncio.run(two_gets())
    third, _ = asyncio.run(two_gets())
    assert first is second
    assert third is not first
