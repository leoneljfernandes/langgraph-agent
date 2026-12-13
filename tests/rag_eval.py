"""Pipeline de evaluación RAGAS para el LangGraph-Agent.

Evalúa la calidad del pipeline RAG usando métricas objetivas:

- faithfulness: qué tanto la respuesta alucina vs el contexto recuperado
- context_precision: qué tan relevantes son los chunks recuperados
- context_recall: qué tanto del contexto necesario se recuperó
- answer_relevancy: qué tan relevante es la respuesta a la pregunta

Uso:
    uv run python -m tests.rag_eval                          # Eval completa
    uv run python -m tests.rag_eval --rag-only               # Solo métricas RAG
    uv run python -m tests.rag_eval --json                   # Output como JSON
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Asegurar que el proyecto está en el path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI
from datasets import Dataset

from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    AnswerRelevancy,
)

from backend.config import settings
from backend.tracing import init_telemetry
from backend.embeddings import embed_text
from backend.supabase_client import match_embeddings
from backend.llm import ask_llm, SYSTEM_RAG_PROMPT


# ── Inicialización RAGAS ────────────────────────────────────

def _init_ragas():
    """Inicializa LLM y embeddings de RAGAS vía OpenRouter."""
    client = OpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
    llm = llm_factory(settings.chat_model, client=client)
    return llm, client


_embeddings = None


def _get_embeddings():
    """Modelo de embeddings para AnswerRelevancy (las métricas "collections" exigen
    una interfaz de embeddings moderna; pasarles el LLM falla)."""
    global _embeddings
    if _embeddings is None:
        from ragas.embeddings import embedding_factory

        from openai import AsyncOpenAI  # las métricas se evalúan con ascore(): cliente async

        client = AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
        _embeddings = embedding_factory(
            "openai", model=settings.embedding_model, client=client, interface="modern"
        )
    return _embeddings


# ── Carga de queries ────────────────────────────────────────

def load_rag_queries(path: str | None = None) -> list[dict]:
    """Carga solo las queries de tipo RAG (con ground_truth)."""
    if path is None:
        path = str(Path(__file__).resolve().parent / "golden_queries.json")

    with open(path) as f:
        all_queries = json.load(f)

    return [q for q in all_queries if q["category"] == "rag" and q.get("ground_truth")]


# ── Ejecución del agente ────────────────────────────────────

async def run_agent(question: str) -> dict:
    """Ejecuta el pipeline RAG completo y devuelve respuesta + contextos.

    Esto es el mismo pipeline que usa el endpoint /api/ask,
    pero invocado directamente para evaluación.
    """
    # 1. Embedding
    query_embedding = await embed_text(question)

    # 2. Buscar en pgvector
    results = await match_embeddings(
        embedding=query_embedding,
        match_threshold=settings.similarity_threshold,
        match_count=settings.top_k,
    )

    # 3. Armar contexto
    contexts = [r["content"] for r in results]
    context_parts = []
    for i, r in enumerate(results, start=1):
        source = f"[{i}] {r.get('title', 'Documento')}"
        if r.get("source_url"):
            source += f" ({r['source_url']})"
        context_parts.append(f"Fragmento {i}:\n{r['content']}\n\nFuente: {source}")

    context = "\n---\n".join(context_parts)

    if not results:
        return {
            "answer": "No encontré información relevante en la documentación disponible.",
            "contexts": [],
            "sources": [],
        }

    # 4. Consultar al LLM
    system_prompt = SYSTEM_RAG_PROMPT.format(context=context, question=question)
    answer = await ask_llm(
        system_prompt=system_prompt,
        user_prompt=question,
    )

    return {
        "answer": answer,
        "contexts": contexts,
        "sources": [
            {"title": r.get("title", ""), "source_url": r.get("source_url", "")}
            for r in results
        ],
    }


# ── Métricas RAGAS individuales ─────────────────────────────

async def score_faithfulness(
    llm: Any,
    question: str,
    answer: str,
    contexts: list[str],
) -> float:
    """Evalúa qué tan fiel es la respuesta al contexto recuperado."""
    metric = Faithfulness(llm=llm)
    result = await metric.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
    )
    return result.value


async def score_context_precision(
    llm: Any,
    question: str,
    ground_truth: str,
    contexts: list[str],
) -> float:
    """Evalúa qué tan relevantes son los chunks recuperados."""
    metric = ContextPrecision(llm=llm)
    result = await metric.ascore(
        user_input=question,
        reference=ground_truth,
        retrieved_contexts=contexts,
    )
    return result.value


async def score_context_recall(
    llm: Any,
    question: str,
    ground_truth: str,
    contexts: list[str],
) -> float:
    """Evalúa qué tanto del contexto necesario se recuperó."""
    metric = ContextRecall(llm=llm)
    result = await metric.ascore(
        user_input=question,
        retrieved_contexts=contexts,
        reference=ground_truth,
    )
    return result.value


async def score_answer_relevancy(
    llm: Any,
    question: str,
    answer: str,
) -> float:
    """Evalúa qué tan relevante es la respuesta a la pregunta."""
    metric = AnswerRelevancy(llm=llm, embeddings=_get_embeddings())
    result = await metric.ascore(
        user_input=question,
        response=answer,
    )
    return result.value


# ── Evaluación completa ─────────────────────────────────────

async def eval_rag_query(
    llm: Any,
    query: dict,
) -> dict:
    """Evalúa una query RAG con todas las métricas."""
    question = query["question"]
    ground_truth = query["ground_truth"]

    print(f"  ▶ Ejecutando agente para: {question[:60]}...")
    agent_result = await run_agent(question)

    answer = agent_result["answer"]
    contexts = agent_result["contexts"]

    if not contexts:
        # Retrieval vacío (nada superó el umbral de similitud): RAGAS no puede puntuar sin
        # contextos. Es un fallo real del retrieval, así que cuenta como 0 y no como error.
        print("  ⚠️  Sin fragmentos recuperados: se puntúa 0")
        return {
            "id": query["id"],
            "question": question[:80],
            "faithfulness": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "answer_relevancy": 0.0,
            "chunks_retrieved": 0,
            "answer_length": len(answer),
            "answer_preview": answer[:150],
        }

    print(f"  ▶ Evaluando faithfulness...")
    faithfulness = await score_faithfulness(llm, question, answer, contexts)

    precision = 0.0
    recall = 0.0
    if ground_truth:
        print(f"  ▶ Evaluando context_precision...")
        precision = await score_context_precision(llm, question, ground_truth, contexts)

        print(f"  ▶ Evaluando context_recall...")
        recall = await score_context_recall(llm, question, ground_truth, contexts)

    relevancy = 0.0
    if answer:
        print(f"  ▶ Evaluando answer_relevancy...")
        relevancy = await score_answer_relevancy(llm, question, answer)

    return {
        "id": query["id"],
        "question": question[:80],
        "faithfulness": round(faithfulness, 4),
        "context_precision": round(precision, 4),
        "context_recall": round(recall, 4),
        "answer_relevancy": round(relevancy, 4),
        "chunks_retrieved": len(contexts),
        "answer_length": len(answer),
        "answer_preview": answer[:150],
    }


async def run_rag_evals(
    llm: Any,
    queries: list[dict],
) -> list[dict]:
    """Ejecuta evaluaciones RAGAS sobre todas las queries."""
    results = []
    for i, q in enumerate(queries, start=1):
        print(f"\n[{i}/{len(queries)}] {q['id']}: {q['question'][:60]}...")
        try:
            result = await eval_rag_query(llm, q)
            results.append(result)
            status = "✅" if result["faithfulness"] >= 0.7 else "⚠️"
            print(f"  {status} faithfulness={result['faithfulness']:.3f} "
                  f"precision={result['context_precision']:.3f} "
                  f"recall={result['context_recall']:.3f} "
                  f"relevancy={result['answer_relevancy']:.3f}")
        except Exception as e:
            print(f"  ❌ Error evaluando {q['id']}: {e}")
            results.append({
                "id": q["id"],
                "question": q["question"][:80],
                "error": str(e),
            })
    return results


def compute_summary(results: list[dict]) -> dict:
    """Calcula promedios y resumen de los resultados."""
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {
            "total": len(results),
            "passed": 0,
            "avg_faithfulness": 0,
            "avg_precision": 0,
            "avg_recall": 0,
            "avg_relevancy": 0,
        }

    return {
        "total": len(results),
        "passed": sum(1 for r in valid if r.get("faithfulness", 0) >= 0.7),
        "avg_faithfulness": round(
            sum(r["faithfulness"] for r in valid) / len(valid), 4
        ),
        "avg_context_precision": round(
            sum(r["context_precision"] for r in valid) / len(valid), 4
        ),
        "avg_context_recall": round(
            sum(r["context_recall"] for r in valid) / len(valid), 4
        ),
        "avg_answer_relevancy": round(
            sum(r["answer_relevancy"] for r in valid) / len(valid), 4
        ),
    }


def print_summary(results: list[dict], elapsed: float) -> None:
    """Imprime resumen formateado de la evaluación."""
    summary = compute_summary(results)

    print()
    print("=" * 70)
    print("  📊 Resumen RAGAS — Evaluación de pipeline RAG")
    print("=" * 70)
    print(f"  Total queries:     {summary['total']}")
    print(f"  ✅ Pasaron (faith ≥ 0.7): {summary['passed']}")
    print(f"  ❌ Fallaron:              {summary['total'] - summary['passed']}")
    print()
    print(f"  📈 Faithfulness:     {summary['avg_faithfulness']:.3f}  (target: ≥ 0.9)")
    print(f"  📈 Context Precision: {summary['avg_context_precision']:.3f}  (target: ≥ 0.8)")
    print(f"  📈 Context Recall:    {summary['avg_context_recall']:.3f}  (target: ≥ 0.7)")
    print(f"  📈 Answer Relevancy:  {summary['avg_answer_relevancy']:.3f}  (target: ≥ 0.9)")
    print()
    print(f"  ⏱️  Tiempo total: {elapsed:.1f}s")
    print()

    # Detalle de fallos
    failures = [r for r in results if "error" in r or r.get("faithfulness", 1) < 0.7]
    if failures:
        print("  Detalle de resultados bajos:")
        for r in failures:
            if "error" in r:
                print(f"    ❌ [{r['id']}] {r['question']} — ERROR: {r['error']}")
            else:
                print(f"    ⚠️  [{r['id']}] faith={r['faithfulness']:.3f} "
                      f"prec={r['context_precision']:.3f} "
                      f"rec={r['context_recall']:.3f} "
                      f"rel={r['answer_relevancy']:.3f}")
    print()


def print_json_report(results: list[dict], elapsed: float) -> None:
    """Imprime resultados como JSON."""
    summary = compute_summary(results)
    report = {
        "results": results,
        "summary": summary,
        "elapsed_seconds": round(elapsed, 2),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


async def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph-Agent RAGAS Eval Pipeline")
    parser.add_argument(
        "--rag-only",
        action="store_true",
        help="Evaluar solo métricas RAG (más rápido si no hay ground_truth)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output como JSON",
    )
    parser.add_argument(
        "--queries",
        type=str,
        default=None,
        help="Ruta al archivo de golden queries",
    )
    args = parser.parse_args()

    # Igual que el backend: las llamadas al LLM quedan trazadas (Tempo/LangFuse)
    init_telemetry()

    if not settings.openrouter_api_key:
        print("❌ OPENROUTER_API_KEY no configurada. Configurá el .env primero.")
        sys.exit(1)

    # Inicializar RAGAS
    llm, _client = _init_ragas()

    # Cargar queries
    queries = load_rag_queries(args.queries)
    print(f"📋 Cargadas {len(queries)} golden queries RAG")
    print(f"🤖 Modelo: {settings.chat_model}")
    print()

    start = time.time()

    # Ejecutar evaluaciones
    results = await run_rag_evals(llm, queries)

    elapsed = time.time() - start

    if args.json:
        print_json_report(results, elapsed)
    else:
        print_summary(results, elapsed)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())