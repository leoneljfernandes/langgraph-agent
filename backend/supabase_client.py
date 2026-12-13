"""Cliente Supabase con pgvector."""

from __future__ import annotations

from supabase import create_client, Client

from backend.config import settings


def get_supabase() -> Client:
    """Devuelve una instancia del cliente Supabase (service_role)."""
    return create_client(
        settings.supabase_url,
        settings.supabase_service_key,
    )


async def match_embeddings(
    embedding: list[float],
    match_threshold: float = 0.7,
    match_count: int = 5,
) -> list[dict]:
    """Busca los chunks más similares al embedding dado."""
    supabase = get_supabase()
    resp = supabase.rpc(
        "match_embeddings",
        {
            "query_embedding": embedding,
            "match_threshold": match_threshold,
            "match_count": match_count,
        },
    ).execute()
    return resp.data if resp.data else []


async def get_document_hash(source_url: str) -> str | None:
    """Devuelve el hash del contenido ya ingerido para esa URL, si existe."""
    supabase = get_supabase()
    resp = (
        supabase.table("documents")
        .select("content_hash")
        .eq("source_url", source_url)
        .limit(1)
        .execute()
    )
    return resp.data[0]["content_hash"] if resp.data else None


async def replace_document(
    *,
    title: str,
    source_url: str,
    source_type: str,
    metadata: dict,
    content_hash: str,
    chunks: list[dict],
) -> str:
    """Crea o actualiza un documento y reemplaza sus chunks en una transacción.

    Cada chunk es {"chunk_index", "content", "embedding", "metadata"}.
    Devuelve el id del documento.
    """
    supabase = get_supabase()
    resp = supabase.rpc(
        "replace_document",
        {
            "p_title": title,
            "p_source_url": source_url,
            "p_source_type": source_type,
            "p_metadata": metadata,
            "p_content_hash": content_hash,
            "p_chunks": chunks,
        },
    ).execute()
    return resp.data
