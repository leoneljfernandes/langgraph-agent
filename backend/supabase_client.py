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


async def upsert_document(
    title: str, source_url: str, source_type: str, metadata: dict | None = None
) -> str:
    """Crea un documento y devuelve su ID."""
    supabase = get_supabase()
    resp = (
        supabase.table("documents")
        .insert(
            {
                "title": title,
                "source_url": source_url,
                "source_type": source_type,
                "metadata": metadata or {},
            }
        )
        .execute()
    )
    return resp.data[0]["id"]


async def upsert_chunks(
    document_id: str,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> None:
    """Inserta chunks con sus embeddings."""
    supabase = get_supabase()
    rows = [
        {
            "document_id": document_id,
            "chunk_index": i,
            "content": c["content"],
            "embedding": emb,
            "metadata": c.get("metadata", {}),
        }
        for i, (c, emb) in enumerate(zip(chunks, embeddings, strict=False))
    ]
    supabase.table("embeddings").insert(rows).execute()