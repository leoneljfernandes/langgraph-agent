"""Memoria de conversación persistente en Supabase.

Cada sesión tiene un historial de mensajes almacenado en la
tabla `conversations` como JSON.
"""

from __future__ import annotations

from datetime import datetime, timezone

from backend.supabase_client import get_supabase


async def load_history(session_id: str, limit: int = 10) -> list[dict]:
    """Carga el historial de una sesión, hasta `limit` mensajes."""
    supabase = get_supabase()
    resp = (
        supabase.table("conversations")
        .select("messages")
        .eq("session_id", session_id)
        .limit(1)
        .execute()
    )
    if resp.data and len(resp.data) > 0:
        messages = resp.data[0].get("messages", [])
        return messages[-limit:] if messages else []
    return []


async def save_exchange(
    session_id: str,
    user_message: str,
    assistant_message: str,
    metadata: dict | None = None,
) -> None:
    """Guarda un intercambio (user + assistant) en el historial."""
    supabase = get_supabase()

    # Cargar historial existente
    existing = await load_history(session_id, limit=100)

    # Agregar nuevo exchange
    now = datetime.now(timezone.utc).isoformat()
    existing.append({
        "role": "user",
        "content": user_message,
        "timestamp": now,
    })
    existing.append({
        "role": "assistant",
        "content": assistant_message,
        "timestamp": now,
    })

    # Upsert: si existe la sesión, actualizar; si no, insertar
    resp = (
        supabase.table("conversations")
        .select("id")
        .eq("session_id", session_id)
        .limit(1)
        .execute()
    )

    if resp.data and len(resp.data) > 0:
        supabase.table("conversations").update({
            "messages": existing,
            "updated_at": now,
        }).eq("session_id", session_id).execute()
    else:
        supabase.table("conversations").insert({
            "session_id": session_id,
            "messages": existing,
            "metadata": metadata or {},
        }).execute()