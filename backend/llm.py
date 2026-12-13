"""Fábrica de clientes OpenAI para OpenRouter."""

from __future__ import annotations

import importlib
from types import ModuleType

from openai import AsyncOpenAI, OpenAI

from backend.config import settings


def _openai_module() -> ModuleType:
    """`langfuse.openai` si LangFuse está configurado; si no, `openai`.

    `langfuse.openai` se importa solo con LangFuse activo: al importarse
    instrumenta el SDK de OpenAI y cada llamada crea una generation (con
    tokens y costo) hija del span activo, p. ej. `node.synthesize`.
    """
    if settings.langfuse_enabled:
        return importlib.import_module("langfuse.openai")
    return importlib.import_module("openai")


def openai_client() -> OpenAI:
    """Cliente síncrono para OpenRouter."""
    return _openai_module().OpenAI(**settings.openai_client_kwargs)


def async_openai_client() -> AsyncOpenAI:
    """Cliente asíncrono para OpenRouter."""
    return _openai_module().AsyncOpenAI(**settings.openai_client_kwargs)
