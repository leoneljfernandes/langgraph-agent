"""Router node: clasifica la intención de la pregunta.

Usa un LLM chico (gpt-4o-mini) para decidir si la pregunta
necesita RAG (docs locales), web search (info fresca), o ambas.
"""

from __future__ import annotations

from openai import OpenAI

from backend.config import settings
from backend.llm import openai_client
from backend.metrics import record_llm_error, record_llm_usage
from backend.agent.state import AgentState, Route

SYSTEM_PROMPT = """Clasificá la siguiente pregunta del usuario en una de estas categorías:

- **rag**: Pregunta sobre conceptos técnicos, APIs, frameworks, librerías, documentación.
  Ej: "¿Qué es StateGraph?", "Cómo usar pgvector con LangChain", "Explicame MCP"

- **web**: Pregunta sobre información actual, versiones recientes, noticias, precios, eventos.
  Ej: "Cuál es la última versión de LangGraph", "Noticias sobre MCP"

- **both**: Pregunta que combina conceptos técnicos con información actualizada.
  Ej: "Cómo implementar RAG con la última versión de LangChain", "Ejemplos actuales de agentes con MCP"

Las preguntas sobre la propia conversación ("¿Qué pregunté antes?", "Resumí lo anterior") y los saludos
("Hola", "Gracias") se clasifican como **rag**: se responden con el historial, nunca con la web.

Respondé SOLO con una línea con el formato:
rag|web|both|razón breve

Sin explicación adicional, sin markdown."""


def _get_client() -> OpenAI:
    return openai_client()


async def router_node(state: AgentState) -> AgentState:
    """Clasifica la pregunta y decide qué herramientas usar."""
    client = _get_client()

    try:
        resp = client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": state["question"]},
            ],
            temperature=0.1,
            max_tokens=100,
        )
    except Exception:
        # El router no hace fail open: se cuenta el error y se propaga
        record_llm_error("router")
        raise

    record_llm_usage("router", getattr(resp, "usage", None))
    raw = resp.choices[0].message.content or "rag|default"
    parts = raw.split("|", 1)
    route_str = parts[0].strip().lower()
    reason = parts[1].strip() if len(parts) > 1 else ""

    # Validar que sea una ruta conocida
    if route_str not in ("rag", "web", "both"):
        route_str = "rag"  # fallback seguro

    return {
        **state,
        "route": route_str,  # type: ignore
        "route_reason": reason,
    }