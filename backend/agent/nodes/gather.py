"""Gather node: mergea contextos de todas las fuentes en un texto único."""

from __future__ import annotations

from backend.agent.state import AgentState
from backend.guardrails.web_content import UNTRUSTED_TAG


def build_citations(chunks: list[dict], web_results: list[dict]) -> list[dict]:
    """Arma todas las citas: primero la documentación (1..n), luego la web (n+1..)."""
    citations = []
    for i, r in enumerate(chunks, start=1):
        title = r.get("title", "")
        # `metadata` puede faltar o ser None si la migración no está aplicada.
        headings = (r.get("metadata") or {}).get("headings")
        citations.append({
            "index": i,
            "title": f"{title} › {headings}" if headings else title,
            "source_url": r.get("source_url", ""),
            "snippet": r["content"][:200],
            "similarity": r.get("similarity", 0),
            "kind": "doc",
        })

    for i, r in enumerate(web_results, start=len(chunks) + 1):
        citations.append({
            "index": i,
            "title": r.get("title", "Sin título"),
            "source_url": r.get("url", ""),
            "snippet": r.get("snippet", "")[:200],
            "similarity": None,
            "kind": "web",
        })

    return citations


async def gather_node(state: AgentState) -> AgentState:
    """Ensambla el contexto final combinando chunks y web."""
    parts = []

    # 1. Chunks de RAG
    for i, r in enumerate(state.get("retrieved_chunks", []), start=1):
        source = f"[{i}] {r.get('title', 'Documento')}"
        if r.get("source_url"):
            source += f" ({r['source_url']})"
        parts.append(f"Fragmento {i}:\n{r['content']}\n\nFuente: {source}")

    # 2. Resultados web (desde MCP web-search). Se numeran a continuación de los
    # fragmentos RAG para que las citas [N] del LLM coincidan con `citations`.
    offset = len(state.get("retrieved_chunks", []))
    for i, r in enumerate(state.get("web_results", []), start=offset + 1):
        title = r.get("title", "Sin título")
        snippet = r.get("snippet", "")
        url = r.get("url", "")
        # Todo lo que viene de la web (título y URL incluidos) va dentro del bloque.
        parts.append(
            f"<{UNTRUSTED_TAG}>\n"
            f"Fragmento {i} (web): {title}\n{snippet}\n\nFuente: [{i}] {title} ({url})\n"
            f"</{UNTRUSTED_TAG}>"
        )

    context = "\n---\n".join(parts) if parts else ""

    return {
        **state,
        "context": context,
        "citations": build_citations(
            state.get("retrieved_chunks", []), state.get("web_results", [])
        ),
    }
