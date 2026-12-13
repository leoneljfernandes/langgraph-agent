"""Servicio de chat LLM vía OpenRouter y fábrica de clientes OpenAI."""

from __future__ import annotations

import importlib
from types import ModuleType

from openai import AsyncOpenAI, OpenAI

from backend.config import settings

_client: OpenAI | None = None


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


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = openai_client()
    return _client


async def ask_llm(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> str:
    """Envía un prompt al LLM y devuelve la respuesta textual."""
    client = _get_client()
    resp = client.chat.completions.create(
        model=model or settings.chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content or ""


SYSTEM_RAG_PROMPT = """Eres un asistente de documentación técnica especializado en LangChain, LangGraph, y el ecosistema de agentes LLM.

Reglas:
1. Respondé SOLO con la información presente en los fragmentos de documentación que te doy como contexto.
2. Si los fragmentos no contienen la respuesta, decí "No encontré información sobre esto en la documentación disponible."
3. Cada afirmación debe ir seguida de una cita al fragmento fuente: [N°] donde N° es el índice del fragmento.
4. Si usás múltiples fragmentos, citá cada uno individualmente.
5. Respondé en español.
6. No alucines APIs, funciones o comportamientos que no estén en los fragmentos.

Contexto disponible:
{context}

Pregunta del usuario: {question}"""