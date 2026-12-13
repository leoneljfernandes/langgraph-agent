"""Servicio de embeddings vía OpenRouter."""

from __future__ import annotations

import asyncio

from openai import AsyncOpenAI

from backend.config import settings
from backend.llm import async_openai_client

_client: AsyncOpenAI | None = None
_client_loop: asyncio.AbstractEventLoop | None = None


def _get_client() -> AsyncOpenAI:
    """Cliente compartido por event loop.

    El pool de conexiones queda atado al loop que lo creó, y la CLI hace un
    `asyncio.run` por pregunta: al cambiar de loop hay que crear otro cliente.
    """
    global _client, _client_loop
    loop = asyncio.get_running_loop()
    if _client is None or _client_loop is not loop:
        _client = async_openai_client()
        _client_loop = loop
    return _client


def _batches(texts: list[str], max_inputs: int, max_chars: int) -> list[list[str]]:
    """Parte `texts` en lotes, en orden, sin superar ninguno de los dos límites.

    Un texto que por sí solo supera `max_chars` va en un lote propio.
    """
    batches: list[list[str]] = []
    current: list[str] = []
    chars = 0
    for text in texts:
        if current and (len(current) >= max_inputs or chars + len(text) > max_chars):
            batches.append(current)
            current, chars = [], 0
        current.append(text)
        chars += len(text)
    if current:
        batches.append(current)
    return batches


async def embed_text(text: str) -> list[float]:
    """Genera embedding para un texto vía OpenRouter.

    Usa el modelo configurado en OPENROUTER_EMBEDDING_MODEL.
    """
    resp = await _get_client().embeddings.create(
        model=settings.embedding_model,
        input=text,
    )
    return resp.data[0].embedding


async def embed_batch(
    texts: list[str], *, max_inputs: int = 96, max_chars: int = 100_000
) -> list[list[float]]:
    """Genera embeddings en lotes, en el mismo orden que `texts`."""
    vectors: list[list[float]] = []
    for batch in _batches(texts, max_inputs, max_chars):
        resp = await _get_client().embeddings.create(
            model=settings.embedding_model,
            input=batch,
        )
        # `index` es relativo al lote y la API no garantiza el orden de `data`
        indexed = {e.index: list(e.embedding) for e in resp.data}
        vectors.extend(indexed[i] for i in range(len(batch)))
    return vectors
