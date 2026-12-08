"""RAG service: orquesta embedding → pgvector → LLM.

Usa @observe() de LangFuse para tracing automático.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.config import settings
from backend.embeddings import embed_text
from backend.supabase_client import match_embeddings
from backend.llm import ask_llm, SYSTEM_RAG_PROMPT
from backend.tracing import observe_if_enabled as observe


@dataclass
class RagResult:
    answer: str
    citations: list[dict] = field(default_factory=list)
    chunks: list[dict] = field(default_factory=list)


@observe(name="rag_pipeline", as_type="chain")
async def ask(question: str) -> RagResult:
    """Pipeline RAG completo: embedding → search → llm → respuesta con citas."""

    # 1. Generar embedding de la pregunta
    query_embedding = await _embed_question(question)

    # 2. Buscar en pgvector
    results = await _search_vectorstore(query_embedding)

    # 3. Armar contexto con los chunks + fuentes
    context_parts = []
    citations = []
    for i, r in enumerate(results, start=1):
        source = f"[{i}] {r.get('title', 'Documento')}"
        if r.get("source_url"):
            source += f" ({r['source_url']})"
        context_parts.append(f"Fragmento {i}:\n{r['content']}\n\nFuente: {source}")
        citations.append({
            "index": i,
            "title": r.get("title", ""),
            "source_url": r.get("source_url", ""),
            "snippet": r["content"][:200],
            "similarity": r.get("similarity", 0),
        })

    context = "\n---\n".join(context_parts)

    if not results:
        return RagResult(
            answer="No encontré información relevante en la documentación disponible.",
            citations=[],
            chunks=[],
        )

    # 4. Consultar al LLM con contexto
    system_prompt = SYSTEM_RAG_PROMPT.format(context=context, question=question)
    answer = await ask_llm(system_prompt, question)

    return RagResult(
        answer=answer,
        citations=citations,
        chunks=[{"id": r["id"], "content": r["content"][:300]} for r in results],
    )


@observe(name="embed_question", as_type="embedding")
async def _embed_question(question: str) -> list[float]:
    return await embed_text(question)


@observe(name="vector_search", as_type="retriever")
async def _search_vectorstore(embedding: list[float]) -> list[dict]:
    return await match_embeddings(
        embedding=embedding,
        match_threshold=settings.similarity_threshold,
        match_count=settings.top_k,
    )