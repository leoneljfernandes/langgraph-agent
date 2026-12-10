"""Pipeline de ingestión: descarga docs → chunk → embedding → pgvector."""

from __future__ import annotations

import re
import httpx
from html.parser import HTMLParser

from backend.config import settings
from backend.embeddings import embed_batch
from backend.supabase_client import upsert_document, upsert_chunks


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


def clean_text(text: str) -> str:
    """Normaliza el texto y remueve bloques de navegación."""
    # Remover bloques "Documentation Index" que aparecen en todas las páginas de Mintlify
    text = re.sub(
        r"> ## Documentation Index.*?further\.",
        "",
        text,
        flags=re.DOTALL,
    )
    # Remover líneas de edición (Edit this page, file an issue)
    text = re.sub(r"\[Edit this page.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[file an issue.*?\]\(.*?\)", "", text)
    # Remover líneas de más de 200 chars sin espacios (código base64, etc.)
    text = re.sub(r"(?m)^[^\s]{200,}$\n?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    lines = text.split("\n")
    cleaned = [l for l in lines if len(l.strip()) > 10]
    return "\n".join(cleaned).strip()


# ── Chunking robusto ────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Divide texto en chunks de ~chunk_size caracteres.

    Intenta cortar por párrafos (doble newline). Si un párrafo es
    más largo que chunk_size, lo divide por oraciones.
    """
    if not text.strip():
        return []

    # Limpiar el texto primero
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Separar en párrafos
    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        para_len = len(para)

        # Si el párrafo solo ya es más grande que chunk_size
        if para_len > chunk_size:
            # Guardar lo acumulado
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0

            # Dividir el párrafo grande por oraciones
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sub_buf: list[str] = []
            sub_len = 0

            for sent in sentences:
                sent_len = len(sent)
                if sub_len + sent_len > chunk_size and sub_buf:
                    # Guardar sub-chunk
                    sub_text = " ".join(sub_buf)
                    chunks.append(sub_text)
                    # Overlap
                    overlap_words = sub_text.split()[-40:]
                    overlap_text = " ".join(overlap_words) if len(overlap_words) >= 40 else ""
                    if overlap_text:
                        sub_buf = [overlap_text]
                        sub_len = len(overlap_text)
                    else:
                        sub_buf = []
                        sub_len = 0
                sub_buf.append(sent)
                sub_len += sent_len

            if sub_buf:
                chunks.append(" ".join(sub_buf))
            continue

        # Párrafo normal: acumular
        if current_len + para_len > chunk_size and current:
            chunks.append("\n\n".join(current))
            # Overlap: últimos ~40 palabras del chunk anterior
            last_text = "\n\n".join(current)
            words = last_text.split()
            overlap_text = " ".join(words[-40:]) if len(words) > 40 else words[-1] if words else ""
            current = [overlap_text] if overlap_text else []
            current_len = len(overlap_text) if overlap_text else 0

        current.append(para)
        current_len += para_len

    if current:
        chunks.append("\n\n".join(current))

    # Filtrar chunks demasiado pequeños (menos de 50 chars)
    return [c for c in chunks if len(c) >= 50]


# ── Download + chunk + embed + upsert ───────────────────────

async def fetch_page(url: str) -> str:
    """Descarga una página y devuelve el texto limpio."""
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        # Try markdown first (Mintlify sites)
        md_url = url.rstrip("/") + ".md"
        resp = await client.get(
            md_url,
            headers={
                "User-Agent": "LangGraph-Agent/1.0 (educational RAG project)",
                "Accept": "text/markdown, text/html",
            },
        )

        if resp.status_code == 200 and "markdown" in resp.headers.get("content-type", ""):
            text = resp.text
        else:
            resp = await client.get(
                url,
                headers={
                    "User-Agent": "LangGraph-Agent/1.0 (educational RAG project)",
                },
            )
            resp.raise_for_status()
            text = html_to_text(resp.text)

        return clean_text(text)


async def ingest_source(source: dict) -> int:
    """Ingiere una fuente de documentación: todas sus páginas."""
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

        chunks = chunk_text(
            raw_text,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        print(f"    {len(chunks)} chunks (total: {len(raw_text)} chars)")

        if not chunks:
            continue

        print(f"    Generando embeddings...")
        embeddings = await embed_batch(chunks)

        doc_id = await upsert_document(
            title=source["title"],
            source_url=page_url,
            source_type=source["source_type"],
            metadata={"source_id": source["id"], "page_url": page_url},
        )

        chunk_records = [
            {"content": c, "metadata": {"source_id": source["id"], "page_url": page_url}}
            for c in chunks
        ]
        await upsert_chunks(doc_id, chunk_records, embeddings)
        total_chunks += len(chunks)
        print(f"    ✅ {len(chunks)} chunks guardados")

    return total_chunks


async def ingest_all():
    """Ingiere todas las fuentes de documentación."""
    total = 0
    for source in DOC_SOURCES:
        print(f"\n{'='*60}")
        print(f"Ingiriendo: {source['title']}")
        print(f"{'='*60}")
        try:
            n = await ingest_source(source)
            total += n
            print(f"  ✔ {source['id']}: {n} chunks")
        except Exception as e:
            print(f"  ✗ Error en {source['id']}: {e}")

    print(f"\n{'='*60}")
    print(f"Ingestión completa: {total} chunks insertados en total.")
    print(f"{'='*60}")