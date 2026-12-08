"""Servicio de chat LLM vía OpenRouter."""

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