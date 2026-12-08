"""Configuración de LangFuse para tracing.

Usa el decorador @observe() en las funciones clave del pipeline.
Si LangFuse no está configurado, las funciones se ejecutan sin tracing.
"""

from __future__ import annotations

import functools
import logging

from langfuse import Langfuse
from langfuse._client.observe import observe

from backend.config import settings

logger = logging.getLogger("langfuse")
logger.setLevel(logging.ERROR)

_langfuse: Langfuse | None = None


def init_langfuse():
    """Inicializa LangFuse si hay credenciales."""
    global _langfuse
    if _langfuse is None and settings.langfuse_public_key and settings.langfuse_secret_key:
        _langfuse = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )


def observe_if_enabled(**kwargs):
    """Wrapper sobre @observe que no traza si LangFuse no está configurado.

    Uso: @observe_if_enabled(name='mi_funcion')
    """
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        return observe(**kwargs)
    # No-op decorator
    def noop(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **wkwargs):
            return await fn(*args, **wkwargs)
        return wrapper
    return noop


__all__ = ["init_langfuse", "observe_if_enabled"]