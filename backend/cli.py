"""CLI entrypoints para tareas de administración.

Uso:
    uv run langgraph-agent serve         # Inicia el servidor FastAPI
    uv run langgraph-agent ingest         # Corre el pipeline de ingestión
    uv run langgraph-agent schema         # Imprime el schema SQL de Supabase
    uv run langgraph-agent ask            # Modo interactivo de preguntas
"""

from __future__ import annotations

import sys
import os


def main():
    args = sys.argv[1:] if len(sys.argv) > 1 else ["serve"]

    if args[0] == "serve":
        _serve()
    elif args[0] == "ingest":
        _ingest()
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


def _ingest():
    import asyncio
    from backend.ingest import ingest_all
    asyncio.run(ingest_all())


def _schema():
    schema_path = "supabase/migrations/20250101000001_initial_schema.sql"
    with open(schema_path) as f:
        print(f.read())


def _ask():
    """Modo interactivo: preguntale al agente desde la terminal."""
    import asyncio
    from backend.agent import ask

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
                print(f"    [{c['index']}] {c['title']} (sim: {c['similarity']:.2f})")
        print()


if __name__ == "__main__":
    main()