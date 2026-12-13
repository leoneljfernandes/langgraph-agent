"""Formato del historial de conversación para los prompts."""

from __future__ import annotations


def format_history(history: list[dict], *, max_messages: int = 6, max_chars: int = 500) -> str:
    """Devuelve los últimos mensajes como bloque de texto, o "" si no hay historial."""
    if not history:
        return ""

    lines = []
    for m in history[-max_messages:]:
        role = "Usuario" if m["role"] == "user" else "Asistente"
        lines.append(f"{role}: {m['content'][:max_chars]}")  # truncar para no saturar
    return "Historial de la conversación:\n" + "\n".join(lines)
