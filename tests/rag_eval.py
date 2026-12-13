"""Pipeline de evaluación RAGAS para el LangGraph-Agent.

Evalúa la calidad del pipeline RAG usando métricas objetivas:

- faithfulness: qué tanto la respuesta alucina vs el contexto recuperado
- context_precision: qué tan relevantes son los chunks recuperados
- context_recall: qué tanto del contexto necesario se recuperó
- answer_relevancy: qué tan relevante es la respuesta a la pregunta

Las preguntas web no tienen respuesta de referencia: `eval_web_query` las puntúa con
faithfulness (contra los snippets web), answer_relevancy y si la respuesta cita la web
(la batería se corre con `tests/eval_runner.py --web`).

Uso:
    uv run python -m tests.rag_eval                          # Eval completa
    uv run python -m tests.rag_eval --rag-only               # Solo métricas RAG
    uv run python -m tests.rag_eval --json                   # Output como JSON
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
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

from backend.agent import ask as agent_ask
from backend.agent.nodes.output_guard import HALLUCINATION_NOTE_MARKER
from backend.config import settings
from backend.guardrails.output import SOURCES_BLOCK_MARKER
from backend.tracing import init_telemetry


# ── Inicialización RAGAS ────────────────────────────────────

def _init_ragas():
    """Inicializa el LLM juez de RAGAS vía OpenRouter."""
    client = OpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
    model = settings.eval_judge_model
    # max_tokens: con los 1024 por defecto, el veredicto de una respuesta larga se trunca
    llm = llm_factory(model, client=client, max_tokens=4096)
    if model.startswith("anthropic/"):
        # Claude no admite temperature ni top_p, y ragas los manda por defecto
        # cuando el provider es "openai" (el caso de OpenRouter)
        llm.model_args.pop("temperature", None)
        llm.model_args.pop("top_p", None)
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

def _model_text(answer: str) -> str:
    """La respuesta sin lo que agrega el guard (nota de alucinación y bloque de fuentes)."""
    answer = answer.split(HALLUCINATION_NOTE_MARKER)[0]
    return answer.split(SOURCES_BLOCK_MARKER)[0]


async def run_agent(question: str) -> dict:
    """Ejecuta el agente real (el grafo LangGraph) y devuelve respuesta + contextos.

    Sin `session_id`: no carga ni guarda historial. La respuesta se corta antes de
    la nota de alucinación y del bloque de fuentes: se evalúa el texto del modelo,
    no lo que agrega el guard.
    """
    result = await agent_ask(question)
    return {
        "answer": _model_text(result.answer),
        "contexts": result.contexts,
        "route": result.route,
        "sources": [
            {"title": c.get("title", ""), "source_url": c.get("source_url", "")}
            for c in result.citations
            if c.get("kind") != "web"  # hit@k mide lo recuperado de la base documental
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

def _score(value: float) -> float:
    """Redondea un puntaje de RAGAS; NaN cuenta como 0.

    ragas devuelve NaN si no hay nada que verificar; un NaN pasaría cualquier umbral.
    """
    return 0.0 if math.isnan(value) else round(value, 4)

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
    expected = set(query.get("expected_sources") or [])
    retrieval_hit = any(s["source_url"] in expected for s in agent_result["sources"])

    if not contexts:
        # Sin contextos (retrieval vacío, búsqueda web sin resultados o pregunta bloqueada
        # por el input guard) RAGAS no puede puntuar. Es un fallo real del agente, así que
        # cuenta como 0 y no como error.
        cause = f"ruta {agent_result['route']}" if agent_result["route"] else "bloqueada por el input guard"
        print(f"  ⚠️  Sin contextos ({cause}): se puntúa 0")
        return {
            "id": query["id"],
            "question": question[:80],
            "route": agent_result["route"],
            "faithfulness": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "answer_relevancy": 0.0,
            "chunks_retrieved": 0,
            "retrieval_hit": False,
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
        "route": agent_result["route"],
        "faithfulness": _score(faithfulness),
        "context_precision": _score(precision),
        "context_recall": _score(recall),
        "answer_relevancy": _score(relevancy),
        "chunks_retrieved": len(contexts),
        "retrieval_hit": retrieval_hit,
        "answer_length": len(answer),
        "answer_preview": answer[:150],
    }


async def eval_web_query(llm: Any, query: dict) -> dict:
    """Evalúa una query web, sin respuesta de referencia.

    Solo cuentan los resultados web: los contextos y las citas comparten orden, así
    que los snippets web son los que corresponden a citas `kind="web"`. Sin
    resultados web todo vale 0: es un fallo del agente (o del buscador).
    """
    question = query["question"]
    result = await agent_ask(question)
    answer = _model_text(result.answer)
    web = [
        (citation["index"], context)
        for citation, context in zip(result.citations, result.contexts)
        if citation.get("kind") == "web"
    ]

    faithfulness = relevancy = 0.0
    if web and answer:
        faithfulness = await score_faithfulness(llm, question, answer, [c for _, c in web])
        relevancy = await score_answer_relevancy(llm, question, answer)

    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return {
        "id": query["id"],
        "route": result.route,
        "faithfulness": _score(faithfulness),
        "answer_relevancy": _score(relevancy),
        "cites_web": any(index in cited for index, _ in web),
        "web_results": len(web),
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
                  f"relevancy={result['answer_relevancy']:.3f} "
                  f"hit={result['retrieval_hit']}")
        except Exception as e:
            print(f"  ❌ Error evaluando {q['id']}: {e}")
            results.append({
                "id": q["id"],
                "question": q["question"][:80],
                "error": str(e),
            })
    return results


def compute_summary(results: list[dict]) -> dict:
    """Calcula promedios y resumen de los resultados.

    `n` es la cantidad de queries promediadas (las que no dieron error). `hit_rate` es
    la fracción con alguna fuente esperada entre las recuperadas (None si no hay datos).
    """
    valid = [r for r in results if "error" not in r]
    n = len(valid)
    hits = [r["retrieval_hit"] for r in valid if "retrieval_hit" in r]
    summary = {
        "total": len(results),
        "n": n,
        "passed": sum(1 for r in valid if r.get("faithfulness", 0) >= 0.7),
        "hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
        "std_faithfulness": round(statistics.pstdev(r["faithfulness"] for r in valid), 4)
        if valid else 0,
    }
    for metric in ("faithfulness", "context_precision", "context_recall", "answer_relevancy"):
        summary[f"avg_{metric}"] = round(sum(r[metric] for r in valid) / n, 4) if n else 0
    return summary


def format_hit_rate(summary: dict) -> str:
    return "sin datos" if summary["hit_rate"] is None else f"{summary['hit_rate']:.3f}"


def print_summary(results: list[dict], elapsed: float) -> None:
    """Imprime resumen formateado de la evaluación."""
    summary = compute_summary(results)

    print()
    print("=" * 70)
    print("  📊 Resumen RAGAS — Evaluación de pipeline RAG")
    print("=" * 70)
    print(f"  Generador:         {settings.chat_model}")
    print(f"  Juez:              {settings.eval_judge_model}")
    print(f"  Total queries:     {summary['total']}")
    print(f"  ✅ Pasaron (faith ≥ 0.7): {summary['passed']}")
    print(f"  ❌ Fallaron:              {summary['total'] - summary['passed']}")
    print()
    n = summary["n"]
    print(f"  📈 Faithfulness:     {summary['avg_faithfulness']:.3f} "
          f"± {summary['std_faithfulness']:.3f}  n={n}  (target: ≥ 0.9)")
    print(f"  📈 Context Precision: {summary['avg_context_precision']:.3f}  n={n}  (target: ≥ 0.8)")
    print(f"  📈 Context Recall:    {summary['avg_context_recall']:.3f}  n={n}  (target: ≥ 0.7)")
    print(f"  📈 Answer Relevancy:  {summary['avg_answer_relevancy']:.3f}  n={n}  (target: ≥ 0.9)")
    print(f"  🎯 Hit rate:          {format_hit_rate(summary)}  n={n}  (target: ≥ 0.8)")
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
        "generator_model": settings.chat_model,
        "judge_model": settings.eval_judge_model,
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
    print(f"🤖 Generador: {settings.chat_model}")
    print(f"⚖️  Juez: {settings.eval_judge_model}")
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