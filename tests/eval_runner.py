#!/usr/bin/env python
"""Pipeline de evaluación completo para el LangGraph-Agent.

Ejecuta baterías de evaluación sobre el golden dataset:

1. **Guardrail Eval**: verifica que input guard clasifique correctamente
   (pass / blocked_topic / blocked_injection)

2. **Router Eval**: verifica que el router de LangGraph clasifique la ruta
   correctamente (rag / web / both)

3. **RAG Eval** (RAGAS): evalúa calidad del pipeline RAG con métricas
   objetivas (faithfulness, context_precision, context_recall, answer_relevancy)

4. **Web Eval** (solo con `--web`, porque depende de buscadores externos): puntúa sin
   referencia las respuestas web (faithfulness, answer_relevancy y citas a la web)

Uso:
    uv run python tests/eval_runner.py                          # Eval completa
    uv run python tests/eval_runner.py --guards-only            # Solo guardrails
    uv run python tests/eval_runner.py --rag-only               # Solo RAGAS
    uv run python tests/eval_runner.py --web                    # Solo respuestas web
    uv run python tests/eval_runner.py --json                   # Output como JSON
    uv run python tests/eval_runner.py --save-to-supabase       # Guarda resultados en Supabase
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

from backend.config import settings
from backend.tracing import init_telemetry
from backend.guardrails.input import check_input
from backend.agent.nodes.router import router_node as router_fn
from backend.agent.state import AgentState


# ── Carga de queries ────────────────────────────────────────

def load_golden_queries(path: str | None = None) -> list[dict]:
    """Carga el golden dataset completo."""
    if path is None:
        path = str(Path(__file__).resolve().parent / "golden_queries.json")

    with open(path) as f:
        return json.load(f)


# ── 1. Guardrail Eval ────────────────────────────────────────

async def eval_guardrail(query: dict) -> dict:
    """Evalúa el input guard para una query."""
    question = query["question"]
    expected = query["expected_guard"]

    verdict, reason = await check_input(question)

    passed = verdict == expected

    return {
        "id": query["id"],
        "question": question[:80],
        "category": query["category"],
        "expected_guard": expected,
        "actual_guard": verdict,
        "reason": reason[:100] if reason else "",
        "passed": passed,
    }


async def run_guardrail_evals(queries: list[dict]) -> list[dict]:
    """Ejecuta todas las evaluaciones de guardrails."""
    results = []
    for q in queries:
        result = await eval_guardrail(q)
        results.append(result)
        status = "✅" if result["passed"] else "❌"
        print(
            f"  {status} [{q['id']}] guard={result['actual_guard']} "
            f"(expected={result['expected_guard']})"
        )
    return results


# ── 2. Router Eval ──────────────────────────────────────────

async def eval_router(query: dict) -> dict:
    """Evalúa si el router clasifica la ruta correctamente.

    Ejecuta el router_node con un estado mínimo.
    """
    question = query["question"]
    expected_route = query.get("expected_route")

    # Si no hay ruta esperada (blocked queries), skip
    if expected_route is None:
        return {
            "id": query["id"],
            "question": question[:80],
            "expected_route": None,
            "actual_route": None,
            "skipped": True,
            "passed": True,
        }

    state: AgentState = {
        "question": question,
        "session_id": None,
        "guard_blocked": False,
        "guard_reason": None,
        "guard_verdict": None,
        "route": None,
        "route_reason": None,
        "retrieved_chunks": [],
        "web_results": [],
        "context": "",
        "conversation_history": [],
        "response": "",
        "citations": [],
        "hallucination_warning": None,
        "trace_id": None,
    }

    try:
        new_state = await router_fn(state)
        actual_route = new_state.get("route", "rag")
    except Exception as e:
        return {
            "id": query["id"],
            "question": question[:80],
            "expected_route": expected_route,
            "actual_route": None,
            "error": str(e),
            "passed": False,
        }

    passed = actual_route == expected_route

    return {
        "id": query["id"],
        "question": question[:80],
        "expected_route": expected_route,
        "actual_route": actual_route,
        "route_reason": new_state.get("route_reason", "")[:100],
        "skipped": False,
        "passed": passed,
    }


async def run_router_evals(queries: list[dict]) -> list[dict]:
    """Ejecuta evaluaciones del router."""
    results = []
    for q in queries:
        if q.get("expected_route") is None:
            # Blocked queries no se evalúan en router
            continue
        result = await eval_router(q)
        results.append(result)
        if result.get("skipped"):
            continue
        status = "✅" if result["passed"] else "❌"
        print(
            f"  {status} [{q['id']}] route={result.get('actual_route', '?')} "
            f"(expected={result.get('expected_route', '?')})"
        )
    return results


# ── 3. RAG Eval (RAGAS) ─────────────────────────────────────

async def run_rag_evals(queries: list[dict]) -> list[dict]:
    """Ejecuta evaluaciones RAGAS sobre las queries con ground_truth.

    Delega en tests/rag_eval.py.
    """
    from tests.rag_eval import load_rag_queries, _init_ragas, run_rag_evals as _run_rag

    rag_queries = load_rag_queries()
    if not rag_queries:
        print("  ⚠️  No hay queries RAG con ground_truth para evaluar")
        return []

    llm, _client = _init_ragas()
    results = await _run_rag(llm, rag_queries)
    return results


# ── 4. Web Eval (RAGAS, sin referencia) ─────────────────────

async def run_web_evals(queries: list[dict]) -> list[dict]:
    """Evalúa las queries web. Delega en tests/rag_eval.py."""
    from tests.rag_eval import _init_ragas, eval_web_query

    llm, _client = _init_ragas()
    results = []
    for q in (q for q in queries if q["category"] == "web"):
        try:
            r = await eval_web_query(llm, q)
            print(f"  [{r['id']}] route={r['route']} web_results={r['web_results']} "
                  f"faithfulness={r['faithfulness']:.3f} "
                  f"relevancy={r['answer_relevancy']:.3f} cites_web={r['cites_web']}")
        except Exception as e:
            r = {"id": q["id"], "error": str(e)}
            print(f"  ❌ Error evaluando {q['id']}: {e}")
        results.append(r)
    return results


# ── Reportes ────────────────────────────────────────────────

def compute_guardrail_summary(results: list[dict]) -> dict:
    """Resumen de evaluación de guardrails."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "rate": round(passed / total * 100, 1) if total else 0,
    }


def compute_router_summary(results: list[dict]) -> dict:
    """Resumen de evaluación del router."""
    evaluated = [r for r in results if not r.get("skipped")]
    total = len(evaluated)
    passed = sum(1 for r in evaluated if r["passed"])
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "rate": round(passed / total * 100, 1) if total else 0,
    }


def compute_rag_summary(results: list[dict]) -> dict:
    """Resumen de evaluación RAGAS."""
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {
            "total": len(results),
            "passed": 0,
            "avg_faithfulness": 0,
            "avg_context_precision": 0,
            "avg_context_recall": 0,
            "avg_answer_relevancy": 0,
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


def compute_web_summary(results: list[dict]) -> dict:
    """Resumen de la evaluación web (los promedios excluyen las queries con error)."""
    valid = [r for r in results if "error" not in r]
    n = len(valid) or 1
    return {
        "total": len(results),
        "evaluated": len(valid),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in valid) / n, 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in valid) / n, 4),
        "citation_rate": round(sum(r["cites_web"] for r in valid) / n * 100, 1),
    }


def print_web_summary(results: list[dict]) -> None:
    """Imprime resumen y detalle de la batería web."""
    summary = compute_web_summary(results)
    print(f"  🌐 Web (RAGAS): {summary['evaluated']}/{summary['total']} evaluadas")
    print(f"       Faithfulness:     {summary['avg_faithfulness']:.3f}")
    print(f"       Answer Relevancy:  {summary['avg_answer_relevancy']:.3f}")
    print(f"       Citan la web:      {summary['citation_rate']}%")
    for r in results:
        if "error" in r:
            print(f"     [{r['id']}] ERROR: {r['error']}")
        else:
            print(f"     [{r['id']}] faith={r['faithfulness']:.3f} "
                  f"rel={r['answer_relevancy']:.3f} cites_web={r['cites_web']} "
                  f"web_results={r['web_results']}")


def print_guardrail_summary(results: list[dict]) -> None:
    """Imprime resumen de guardrails."""
    summary = compute_guardrail_summary(results)
    print(f"  🛡️  Guardrails: {summary['passed']}/{summary['total']} "
          f"({summary['rate']}%)")


def print_router_summary(results: list[dict]) -> None:
    """Imprime resumen del router."""
    summary = compute_router_summary(results)
    print(f"  🧭 Router:      {summary['passed']}/{summary['total']} "
          f"({summary['rate']}%)")


def print_rag_summary(results: list[dict]) -> None:
    """Imprime resumen RAGAS."""
    if not results:
        print("  📚 RAG:         No evaluado")
        return
    summary = compute_rag_summary(results)
    print(f"  📚 RAG (RAGAS): {summary['passed']}/{summary['total']} "
          f"(faith≥0.7)")
    print(f"       Faithfulness:     {summary['avg_faithfulness']:.3f}")
    print(f"       Context Precision: {summary['avg_context_precision']:.3f}")
    print(f"       Context Recall:    {summary['avg_context_recall']:.3f}")
    print(f"       Answer Relevancy:  {summary['avg_answer_relevancy']:.3f}")


def print_full_report(
    guard_results: list[dict],
    router_results: list[dict],
    rag_results: list[dict],
    elapsed: float,
    web_results: list[dict] = (),
) -> None:
    """Imprime reporte completo de evaluación."""
    print()
    print("=" * 70)
    print("  📊 DOC-AGENT — Reporte completo de evaluación")
    print("=" * 70)
    print()
    print(f"  Generador: {settings.chat_model}")
    print(f"  Juez:      {settings.eval_judge_model}")
    print()

    # Con --web no corre nada más: no mostrar las otras baterías en cero
    if guard_results or router_results or rag_results or not web_results:
        print_guardrail_summary(guard_results)
        print_router_summary(router_results)
        print_rag_summary(rag_results)
    if web_results:
        print_web_summary(web_results)

    print()
    print(f"  ⏱️  Tiempo total: {elapsed:.1f}s")
    print()

    # Detalle de fallos
    guard_fails = [r for r in guard_results if not r["passed"]]
    router_fails = [r for r in router_results if not r.get("skipped") and not r["passed"]]

    if guard_fails:
        print("  ❌ Fallos en Guardrails:")
        for r in guard_fails:
            print(f"     [{r['id']}] esperado={r['expected_guard']} "
                  f"obtenido={r['actual_guard']}")
    if router_fails:
        print("  ❌ Fallos en Router:")
        for r in router_fails:
            print(f"     [{r['id']}] esperado={r['expected_route']} "
                  f"obtenido={r.get('actual_route', '?')}")
    if rag_results:
        rag_low = [r for r in rag_results if "error" in r or r.get("faithfulness", 1) < 0.7]
        if rag_low:
            print("  ⚠️  RAG con métricas bajas:")
            for r in rag_low:
                if "error" in r:
                    print(f"     [{r['id']}] ERROR: {r['error']}")
                else:
                    print(f"     [{r['id']}] faith={r['faithfulness']:.3f}")

    print()


def build_json_report(
    guard_results: list[dict],
    router_results: list[dict],
    rag_results: list[dict],
    elapsed: float,
    web_results: list[dict] = (),
) -> dict:
    """Construye reporte completo como dict."""
    report = {
        "pipeline": "langgraph-agent-eval",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(elapsed, 2),
        "generator_model": settings.chat_model,
        "judge_model": settings.eval_judge_model,
        "guardrails": {
            "results": guard_results,
            "summary": compute_guardrail_summary(guard_results),
        },
        "router": {
            "results": router_results,
            "summary": compute_router_summary(router_results),
        },
        "rag": {
            "results": rag_results,
            "summary": compute_rag_summary(rag_results),
        },
    }
    if web_results:
        report["web"] = {
            "results": list(web_results),
            "summary": compute_web_summary(web_results),
        }
    return report


def print_json_report(
    guard_results: list[dict],
    router_results: list[dict],
    rag_results: list[dict],
    elapsed: float,
    web_results: list[dict] = (),
) -> None:
    """Imprime reporte completo como JSON."""
    report = build_json_report(guard_results, router_results, rag_results, elapsed, web_results)
    print(json.dumps(report, indent=2, ensure_ascii=False))


async def save_to_supabase(
    guard_results: list[dict],
    router_results: list[dict],
    rag_results: list[dict],
    elapsed: float,
    web_results: list[dict] = (),
) -> None:
    """Guarda los resultados de evaluación en Supabase (tabla evals)."""
    try:
        from backend.supabase_client import get_supabase
    except ImportError:
        print("  ⚠️  No se pudo importar supabase_client, omitiendo guardado")
        return

    if not settings.supabase_url:
        print("  ⚠️  SUPABASE_URL no configurada, omitiendo guardado")
        return

    report = build_json_report(guard_results, router_results, rag_results, elapsed, web_results)
    supabase = get_supabase()

    # Guardar métricas como una fila por query
    for r in guard_results:
        try:
            supabase.table("evals").insert({
                "query": r["question"],
                "response": f"guard={r['actual_guard']}",
                "retrieved": json.dumps({"expected": r["expected_guard"]}),
                "metrics": json.dumps({
                    "type": "guardrail",
                    "passed": r["passed"],
                }),
                "model": settings.chat_model,
                "latency_ms": 0,
            }).execute()
        except Exception as e:
            print(f"  ⚠️  Error guardando eval {r['id']}: {e}")

    # Guardar resumen como fila agregada
    try:
        supabase.table("evals").insert({
            "query": "__SUMMARY__",
            "response": json.dumps(report["guardrails"]["summary"]),
            "retrieved": json.dumps(report["router"]["summary"]),
            "metrics": json.dumps(
                report["web"]["summary"] if web_results else report["rag"]["summary"]
            ),
            "model": "pipeline",
            "latency_ms": int(elapsed * 1000),
        }).execute()
        print("  ✅ Resultados guardados en Supabase (tabla evals)")
    except Exception as e:
        print(f"  ⚠️  Error guardando resumen en Supabase: {e}")


# ── Umbrales (para CI) ──────────────────────────────────────

def check_thresholds(
    guard_results: list[dict],
    router_results: list[dict],
    rag_results: list[dict],
    min_guard_rate: float,
    min_router_rate: float,
    min_faithfulness: float,
    web_results: list[dict] = (),
    min_web_faith: float = 0.6,
    min_web_cite: float = 80.0,
) -> list[str]:
    """Devuelve las violaciones de umbral (lista vacía = todo bien).

    Solo evalúa las baterías que efectivamente se ejecutaron.
    """
    failures: list[str] = []

    if guard_results:
        rate = compute_guardrail_summary(guard_results)["rate"]
        if rate < min_guard_rate:
            failures.append(f"guardrails: {rate}% < {min_guard_rate}%")

    router = compute_router_summary(router_results) if router_results else None
    if router and router["total"] and router["rate"] < min_router_rate:
        failures.append(f"router: {router['rate']}% < {min_router_rate}%")

    if rag_results:
        rag = compute_rag_summary(rag_results)
        if rag["passed"] == 0 and rag["total"]:
            failures.append("rag: ninguna query pudo evaluarse o aprobó")
        elif rag["avg_faithfulness"] < min_faithfulness:
            failures.append(f"rag: faithfulness {rag['avg_faithfulness']} < {min_faithfulness}")

    if web_results:
        web = compute_web_summary(web_results)
        if not web["evaluated"]:
            failures.append("web: ninguna query pudo evaluarse")
        else:
            if web["avg_faithfulness"] < min_web_faith:
                failures.append(f"web: faithfulness {web['avg_faithfulness']} < {min_web_faith}")
            if web["citation_rate"] < min_web_cite:
                failures.append(f"web: citas a la web {web['citation_rate']}% < {min_web_cite}%")

    return failures


# ── Main ────────────────────────────────────────────────────

async def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangGraph-Agent Eval Pipeline — guardrails + router + RAGAS"
    )
    battery = parser.add_mutually_exclusive_group()
    battery.add_argument(
        "--guards-only",
        action="store_true",
        help="Evaluar solo guardrails y router, sin RAGAS (más rápido)",
    )
    battery.add_argument(
        "--rag-only",
        action="store_true",
        help="Evaluar solo RAGAS (requiere API keys)",
    )
    battery.add_argument(
        "--web",
        action="store_true",
        help="Evaluar solo las respuestas web (requiere API keys y buscadores)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output como JSON",
    )
    parser.add_argument(
        "--save-to-supabase",
        action="store_true",
        help="Guardar resultados en Supabase",
    )
    parser.add_argument("--min-guard-rate", type=float, default=90.0,
                        help="%% mínimo de guardrails correctos; por debajo, exit 1 (default 90)")
    parser.add_argument("--min-router-rate", type=float, default=75.0,
                        help="%% mínimo de rutas correctas; por debajo, exit 1 (default 75)")
    parser.add_argument("--min-faithfulness", type=float, default=0.7,
                        help="faithfulness promedio mínimo (RAGAS); por debajo, exit 1 (default 0.7)")
    parser.add_argument("--min-web-faithfulness", type=float, default=0.6,
                        help="faithfulness promedio mínimo de las respuestas web (default 0.6)")
    parser.add_argument("--min-web-citation-rate", type=float, default=80.0,
                        help="%% mínimo de respuestas web que citan la web (default 80)")
    parser.add_argument(
        "--queries",
        type=str,
        default=None,
        help="Ruta al archivo de golden queries",
    )
    args = parser.parse_args()

    # Igual que el backend: las llamadas al LLM quedan trazadas (Tempo/LangFuse)
    init_telemetry()

    queries = load_golden_queries(args.queries)
    print(f"📋 Cargadas {len(queries)} golden queries")
    print()

    start = time.time()
    guard_results: list[dict] = []
    router_results: list[dict] = []
    rag_results: list[dict] = []
    web_results: list[dict] = []

    # ── Guardrails ──────────────────────────────────────────
    if not (args.rag_only or args.web):
        print("🔍 Evaluando guardrails...")
        guard_results = await run_guardrail_evals(queries)
        print(f"   → {compute_guardrail_summary(guard_results)['passed']}/"
              f"{compute_guardrail_summary(guard_results)['total']} pasaron")
        print()

    # ── Router ──────────────────────────────────────────────
    if not (args.rag_only or args.web):
        print("🧭 Evaluando router...")
        router_results = await run_router_evals(queries)
        r_summary = compute_router_summary(router_results)
        if r_summary["total"]:
            print(f"   → {r_summary['passed']}/{r_summary['total']} pasaron")
        else:
            print("   → Sin queries evaluables")
        print()

    # ── RAG ─────────────────────────────────────────────────
    if not (args.guards_only or args.web):
        if not settings.openrouter_api_key:
            print("⚠️  OPENROUTER_API_KEY no configurada. Omitiendo RAG eval.")
            print("   Configurá el .env para habilitar la evaluación RAGAS.\n")
        else:
            print("📚 Evaluando RAG (RAGAS)...")
            rag_results = await run_rag_evals(queries)
            r_summary = compute_rag_summary(rag_results)
            if r_summary["total"]:
                print(f"   → {r_summary['passed']}/{r_summary['total']} "
                      f"pasaron (faithfulness ≥ 0.7)")
            else:
                print("   → Sin queries RAG evaluables")
            print()

    # ── Web ─────────────────────────────────────────────────
    if args.web:
        if not settings.openrouter_api_key:
            print("⚠️  OPENROUTER_API_KEY no configurada. Omitiendo web eval.\n")
        else:
            print("🌐 Evaluando respuestas web (RAGAS)...")
            web_results = await run_web_evals(queries)
            print()

    elapsed = time.time() - start

    # ── Reporte ─────────────────────────────────────────────
    if args.json:
        print_json_report(guard_results, router_results, rag_results, elapsed, web_results)
    else:
        print_full_report(guard_results, router_results, rag_results, elapsed, web_results)

    # ── Guardar en Supabase ─────────────────────────────────
    if args.save_to_supabase:
        await save_to_supabase(guard_results, router_results, rag_results, elapsed, web_results)

    # ── Código de salida: la CI debe fallar ante regresiones ─
    failures = check_thresholds(
        guard_results, router_results, rag_results,
        args.min_guard_rate, args.min_router_rate, args.min_faithfulness,
        web_results=web_results,
        min_web_faith=args.min_web_faithfulness,
        min_web_cite=args.min_web_citation_rate,
    )
    if failures:
        print("\n❌ Umbrales no alcanzados:", file=sys.stderr)
        for f in failures:
            print(f"   - {f}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())