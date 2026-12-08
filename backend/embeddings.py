"""Servicio de embeddings vía OpenRouter."""

from __future__ import annotations

from openai import OpenAI

from backend.config import settings

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
    return _client


async def embed_text(text: str) -> list[float]:
    """Genera embedding para un texto vía OpenRouter.

    Usa el modelo configurado en OPENROUTER_EMBEDDING_MODEL.
    """
    client = _get_client()
    resp = client.embeddings.create(
        model=settings.embedding_model,
        input=text,
    )
    return resp.data[0].embedding


async def embed_batch(texts: list[str]) -> list[list[float]]:
    """Genera embeddings en batch."""
    client = _get_client()
    resp = client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    # Preservar el orden original
    indexed = {e.index: list(e.embedding) for e in resp.data}
    return [indexed[i] for i in range(len(texts))]