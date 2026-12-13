"""CLI entrypoints para tareas de administración.

Uso:
    uv run langgraph-agent serve         # Inicia el servidor FastAPI
    uv run langgraph-agent ingest         # Corre el pipeline de ingestión
    uv run langgraph-agent ingest --force  # Re-embebe aunque no haya cambios
    uv run langgraph-agent schema         # Imprime las migraciones SQL de Supabase
    uv run langgraph-agent ask            # Modo interactivo de preguntas
"""

from __future__ import annotations

import sys
import os
from pathlib import Path


def main():
    args = sys.argv[1:] if len(sys.argv) > 1 else ["serve"]

    if args[0] == "serve":
        _serve()
    elif args[0] == "ingest":
        _ingest(force="--force" in args[1:])
    elif args[0] == "schema":
        _schema()
    elif args[0] == "ask":
        _ask()
    else:
        print(f"Comando desconocido: {args[0]}")
        print("Usa: langgraph-agent [serve|ingest|schema|ask]")
        sys.exit(1)


def _serve():
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)


def _ingest(force: bool = False):
    import asyncio
    from backend.ingest import ingest_all
    asyncio.run(ingest_all(force=force))


def _schema():
    migrations = Path(__file__).resolve().parent.parent / "supabase" / "migrations"
    for path in sorted(migrations.glob("*.sql")):
        print(path.read_text())


def _ask():
    """Modo interactivo: preguntale al agente desde la terminal."""
    import asyncio
    from backend.agent import ask
    from backend.tracing import init_telemetry

    # Igual que el lifespan de FastAPI: provider global antes que LangFuse
    init_telemetry()

    session_id = "cli-session"
    print("🧠 LangGraph-Agent interactivo (escribí 'salir' para terminar)\n")

    while True:
        try:
            q = input("❓ > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not q or q.lower() in ("salir", "exit", "quit"):
            break

        result = asyncio.run(ask(q, session_id=session_id))
        print(f"\n🤖 [{result.route}] {result.answer}\n")
        if result.citations:
            print("  Fuentes:")
            for c in result.citations[:3]:
                sim = c.get("similarity")  # None en fuentes web
                origin = "web" if sim is None else f"sim: {sim:.2f}"
                print(f"    [{c['index']}] {c['title']} ({origin})")
        print()


if __name__ == "__main__":
    main()