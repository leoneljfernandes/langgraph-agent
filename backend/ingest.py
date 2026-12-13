"""Pipeline de ingestión: descarga docs → chunk → embedding → pgvector."""

from __future__ import annotations

import hashlib
import re
import httpx
from html.parser import HTMLParser

from backend.chunking import split_code_segments, split_markdown
from backend.config import settings
from backend.embeddings import embed_batch
from backend.supabase_client import get_document_hash, replace_document


# ── Fuentes de documentación ─────────────────────────────────

DOC_SOURCES = [
    {
        "id": "langgraph",
        "title": "LangGraph Documentation",
        "source_type": "api_doc",
        "pages": [
            "https://docs.langchain.com/oss/python/langgraph/overview.md",
            "https://docs.langchain.com/oss/python/langgraph/quickstart.md",
            "https://docs.langchain.com/oss/python/langgraph/graph-api.md",
            "https://docs.langchain.com/oss/python/langgraph/graph-api-nodes.md",
            "https://docs.langchain.com/oss/python/langgraph/graph-api-state.md",
            "https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow.md",
            "https://docs.langchain.com/oss/python/langgraph/functional-api.md",
            "https://docs.langchain.com/oss/python/langgraph/agentic-rag.md",
            "https://docs.langchain.com/oss/python/langgraph/persistence.md",
            "https://docs.langchain.com/oss/python/langgraph/streaming.md",
            "https://docs.langchain.com/oss/python/langgraph/use-subgraphs.md",
            "https://docs.langchain.com/oss/python/langgraph/interrupts.md",
            "https://docs.langchain.com/oss/python/langgraph/workflows-agents.md",
            "https://docs.langchain.com/oss/python/langgraph/observability.md",
            "https://docs.langchain.com/oss/python/langgraph/deploy.md",
            "https://docs.langchain.com/oss/python/langgraph/thinking-in-graph-api.md",
        ],
    },
    {
        "id": "langchain",
        "title": "LangChain Documentation",
        "source_type": "api_doc",
        "pages": [
            "https://docs.langchain.com/oss/python/langchain/overview.md",
            "https://docs.langchain.com/oss/python/langchain/quickstart.md",
            "https://docs.langchain.com/oss/python/langchain/agents.md",
            "https://docs.langchain.com/oss/python/langchain/tools.md",
            "https://docs.langchain.com/oss/python/langchain/models.md",
            "https://docs.langchain.com/oss/python/langchain/messages.md",
            "https://docs.langchain.com/oss/python/langchain/streaming.md",
            "https://docs.langchain.com/oss/python/langchain/knowledge-base.md",
            "https://docs.langchain.com/oss/python/langchain/long-term-memory.md",
            "https://docs.langchain.com/oss/python/langchain/retrieval-optimization.md",
            "https://docs.langchain.com/oss/python/langchain/guardrails.md",
            "https://docs.langchain.com/oss/python/langchain/structured-output.md",
            "https://docs.langchain.com/oss/python/langchain/context-engineering.md",
            "https://docs.langchain.com/oss/python/langchain/chunking.md",
            "https://docs.langchain.com/oss/python/langchain/deploy.md",
            "https://docs.langchain.com/oss/python/langchain/mcp/index.md",
            "https://docs.langchain.com/oss/python/langchain/mcp/tools.md",
        ],
    },
    {
        "id": "mcp",
        "title": "Model Context Protocol (MCP) Documentation",
        "source_type": "api_doc",
        "pages": [
            "https://modelcontextprotocol.io/docs/concepts/architecture",
            "https://modelcontextprotocol.io/docs/concepts/tools",
            "https://modelcontextprotocol.io/docs/concepts/transports",
            "https://modelcontextprotocol.io/docs/concepts/resources",
            "https://modelcontextprotocol.io/docs/concepts/prompts",
        ],
    },
]


# ── HTML cleaner ─────────────────────────────────────────────

class _TextExtractor(HTMLParser):
    """Extrae texto plano ignorando scripts, styles y nav."""

    def __init__(self):
        super().__init__()
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer"):
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data):
        if self._skip == 0:
            stripped = data.strip()
            if stripped:
                self._parts.append(stripped)

    @property
    def text(self) -> str:
        return "\n\n".join(self._parts)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text


def _clean_prose(text: str) -> str:
    """Remueve el ruido de navegación de un tramo que no es código."""
    # Bloques "Documentation Index" que aparecen en todas las páginas de Mintlify
    text = re.sub(r"> ## Documentation Index.*?further\.", "", text, flags=re.DOTALL)
    # Líneas de edición (Edit this page, file an issue)
    text = re.sub(r"(?m)^\[Edit this page.*$", "", text)
    text = re.sub(r"\[file an issue.*?\]\(.*?\)", "", text)
    # Separadores horizontales
    text = re.sub(r"(?m)^ *([*_-])\1{2,} *$", "", text)
    # Líneas de 200+ chars sin espacios (código base64, etc.)
    text = re.sub(r"(?m)^\S{200,}$", "", text)
    # Espacios repetidos, sin tocar la indentación de listas
    text = re.sub(r"(?<=\S) {2,}", " ", text)
    # El "\n" de cada borde representa la unión con el tramo de código vecino
    return re.sub(r"\n{3,}", "\n\n", f"\n{text}\n")[1:-1]


def clean_text(text: str) -> str:
    """Remueve ruido preservando la estructura markdown y el código intacto."""
    # Front matter YAML con instrucciones para agentes
    text = re.sub(r"\A\s*---\n[\w-]+:.*?\n---\n", "", text, flags=re.DOTALL)
    segments = split_code_segments(text)
    cleaned = [t if is_code else _clean_prose(t) for is_code, t in segments]
    return "\n".join(cleaned).strip("\n").rstrip()


# ── Download + chunk + embed + replace ──────────────────────

def _is_markdown(resp: httpx.Response) -> bool:
    return "markdown" in resp.headers.get("content-type", "")


async def fetch_page(url: str) -> str:
    """Descarga una página y devuelve el texto limpio."""
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        # Try markdown first (Mintlify sites)
        md_url = url if url.endswith(".md") else url.rstrip("/") + ".md"
        headers = {
            "User-Agent": "LangGraph-Agent/1.0 (educational RAG project)",
            "Accept": "text/markdown, text/html",
        }
        resp = await client.get(md_url, headers=headers)
        if md_url != url and not (resp.status_code == 200 and _is_markdown(resp)):
            resp = await client.get(url, headers=headers)
        resp.raise_for_status()

        # El markdown no pasa por el parser HTML: perdería indentación y tags
        text = resp.text if _is_markdown(resp) else html_to_text(resp.text)
        return clean_text(text)


async def ingest_source(source: dict, *, force: bool = False) -> int:
    """Ingiere una fuente de documentación: todas sus páginas.

    Las páginas cuyo contenido no cambió se saltean, salvo con `force`.
    """
    total_chunks = 0

    for page_url in source["pages"]:
        print(f"  → Descargando {page_url}")
        try:
            raw_text = await fetch_page(page_url)
        except Exception as e:
            print(f"    ✗ Error descargando: {e}")
            continue

        if not raw_text or len(raw_text) < 50:
            print(f"    ⚠ página vacía o muy corta, salteando")
            continue

        content_hash = hashlib.sha256(raw_text.encode()).hexdigest()
        if not force and content_hash == await get_document_hash(page_url):
            print("    = sin cambios, salteando")
            continue

        chunks = split_markdown(
            raw_text,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        print(f"    {len(chunks)} chunks (total: {len(raw_text)} chars)")

        if not chunks:
            continue

        print(f"    Generando embeddings...")
        contents = [c.content for c in chunks]
        embeddings = await embed_batch(contents)

        metadata = {"source_id": source["id"], "page_url": page_url}
        await replace_document(
            title=source["title"],
            source_url=page_url,
            source_type=source["source_type"],
            metadata=metadata,
            content_hash=content_hash,
            chunks=[
                {
                    "chunk_index": i,
                    "content": chunk.content,
                    "embedding": embedding,
                    "metadata": {**metadata, "headings": chunk.headings},
                }
                for i, (chunk, embedding) in enumerate(
                    zip(chunks, embeddings, strict=True)
                )
            ],
        )
        total_chunks += len(chunks)
        print(f"    ✅ {len(chunks)} chunks guardados")

    return total_chunks


async def ingest_all(force: bool = False):
    """Ingiere todas las fuentes de documentación."""
    total = 0
    for source in DOC_SOURCES:
        print(f"\n{'='*60}")
        print(f"Ingiriendo: {source['title']}")
        print(f"{'='*60}")
        try:
            n = await ingest_source(source, force=force)
            total += n
            print(f"  ✔ {source['id']}: {n} chunks")
        except Exception as e:
            print(f"  ✗ Error en {source['id']}: {e}")

    print(f"\n{'='*60}")
    print(f"Ingestión completa: {total} chunks guardados en total.")
    print(f"{'='*60}")