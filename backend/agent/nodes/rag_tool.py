"""RAG tool node: busca en pgvector usando el pipeline existente.

Reusa backend.embeddings y backend.supabase_client para
generar el embedding y buscar en pgvector.
"""

from __future__ import annotations

from backend.agent.state import AgentState
from backend.embeddings import embed_text
from backend.supabase_client import match_embeddings
from backend.config import settings


async def rag_tool_node(state: AgentState) -> AgentState:
    """Busca en la base vectorial los chunks más relevantes."""
    question = state["question"]

    # 1. Embedding de la pregunta
    query_embedding = await embed_text(question)

    # 2. Buscar en pgvector
    results = await match_embeddings(
        embedding=query_embedding,
        match_threshold=settings.similarity_threshold,
        match_count=settings.top_k,
    )

    # 3. Armar citas
    citations = []
    for i, r in enumerate(results, start=1):
        source = r.get("title", "Documento")
        if r.get("source_url"):
            source += f" ({r['source_url']})"
        citations.append({
            "index": i,
            "title": r.get("title", ""),
            "source_url": r.get("source_url", ""),
            "snippet": r["content"][:200],
            "similarity": r.get("similarity", 0),
            "kind": "doc",
        })

    # Update parcial: este nodo corre en paralelo con web_search (ruta "both"), y dos
    # nodos de un mismo paso no pueden escribir el mismo canal (p. ej. `question`).
    return {
        "retrieved_chunks": results,
        "citations": citations,
    }