"""Gather node: mergea contextos de todas las fuentes en un texto único."""

from __future__ import annotations

from backend.agent.state import AgentState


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
    citations = list(state.get("citations", []))
    offset = len(state.get("retrieved_chunks", []))
    for i, r in enumerate(state.get("web_results", []), start=offset + 1):
        title = r.get("title", "Sin título")
        snippet = r.get("snippet", "")
        url = r.get("url", "")
        parts.append(f"Fragmento {i} (web): {title}\n{snippet}\n\nFuente: [{i}] {title} ({url})")
        citations.append({
            "index": i,
            "title": title,
            "source_url": url,
            "snippet": snippet[:200],
            "similarity": None,
            "kind": "web",
        })

    context = "\n---\n".join(parts) if parts else ""

    return {
        **state,
        "context": context,
        "citations": citations,
    }