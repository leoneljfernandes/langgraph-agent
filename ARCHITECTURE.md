# Doc-Agent: Arquitectura del Sistema

> Asistente de documentación técnica con RAG + LangGraph + MCP + monitoreo completo.
> Proyecto para aprender y llevar a producción con Vercel + Supabase.

---

## Tabla de contenidos

1. [Visión general](#1-visión-general)
2. [Stack tecnológico](#2-stack-tecnológico)
3. [Arquitectura del sistema](#3-arquitectura-del-sistema)
4. [Modelo de datos (Supabase)](#4-modelo-de-datos-supabase)
5. [Agente LangGraph](#5-agente-langgraph)
6. [MCP Integration](#6-mcp-integration)
7. [Guardrails](#7-guardrails)
8. [Pipeline de Evals](#8-pipeline-de-evals)
9. [Monitoreo: LangFuse + Grafana Stack](#9-monitoreo-langfuse--grafana-stack)
10. [Deploy a producción](#10-deploy-a-producción)
11. [Roadmap fasedo](#11-roadmap-faseado)
12. [Assets existentes que integramos](#12-assets-existentes-que-integramos)

---

## 1. Visión general

**Problema**: Tener que buscar documentación técnica entre múltiples fuentes (docs oficiales, notas personales, web).

**Solución**: Un agente conversacional que:
- Busca en tu base de conocimiento vectorial (RAG)
- Consulta la web en vivo cuando necesita info actualizada
- Usa herramientas MCP para acciones específicas
- Orquesta todo con LangGraph (ruteo, síntesis, verificación)
- Se monitorea con LangFuse + Grafana + Prometheus + Tempo + Loki

**Stack target**: Producción en Vercel + Supabase (PostgreSQL + pgvector).

---

## 2. Stack tecnológico

### Core

| Capa | Tecnología | Por qué |
|------|-----------|---------|
| Lenguaje | **Python 3.15** | LangChain/LangGraph son Python nativos |
| Framework API | **FastAPI** | Ya lo tenés, async nativo |
| Orquestación | **LangGraph** | Grafos de estado para agentes |
| RAG Vector Store | **Supabase + pgvector** | Producción real, sin vendor lock |
| Embeddings | **OpenAI text-embedding-3-small** | 1536 dims, balance calidad/costo |
| LLM | **GPT-4o-mini** (dev) / **GPT-4o** (prod) |
| Frontend | **Next.js (App Router)** → Vercel |
| MCP Framework | **FastMCP** | Ya lo usás en SecondBrain |

### Observabilidad

| Capa | Herramienta | Rol |
|------|------------|-----|
| LLM Tracing | **LangFuse** (self-host) | Trazas de cada call, costos, latencia |
| Trazas distribuidas | **Grafana Tempo** (OpenTelemetry) | Spans del grafo LangGraph |
| Métricas | **Prometheus** | Latencia, tokens, error rate |
| Dashboards | **Grafana** | Visualización de todo lo anterior |
| Logs | **Grafana Loki** | Logs estructurados del agente |

### DevOps

| Herramienta | Uso |
|------------|-----|
| uv | Package manager Python |
| Docker Compose | LangFuse + Grafana stack local |
| Supabase CLI | Migraciones y gestión |
| GitHub Actions | CI + Eval pipeline |
| Vercel CLI | Deploy frontend + edge functions |

---

## 3. Arquitectura del sistema

```
┌──────────────────────────────────────────────────────────────────────────┐
│                            USUARIO                                        │
│                         (Next.js App)                                     │
│                           Vercel Edge                                     │
└─────────────────────────────┬────────────────────────────────────────────┘
                              │ HTTP / SSE (Streaming)
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                        API Layer (FastAPI)                                 │
│                                                                           │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                    LangGraph Agent Graph                            │  │
│  │                                                                     │  │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐      │  │
│  │  │ Input Guard   │───▶│ Router Node  │───▶│ Condition Router │      │  │
│  │  └──────────────┘    └──────┬───────┘    └──────────────────┘      │  │
│  │                             │                                      │  │
│  │              ┌──────────────┼──────────────┐                      │  │
│  │              ▼              ▼              ▼                      │  │
│  │  ┌────────────────┐ ┌──────────────┐ ┌────────────────┐          │  │
│  │  │ RAG Tool Node  │ │ MCP Tool Node│ │ Web Search Node│          │  │
│  │  │ (pgvector)     │ │ (MCP client) │ │ (Tavily/Duck)  │          │  │
│  │  └────────┬───────┘ └──────┬───────┘ └────────┬───────┘          │  │
│  │           │                │                  │                   │  │
│  │           └────────────────┼──────────────────┘                   │  │
│  │                            ▼                                      │  │
│  │  ┌────────────────────────────────────────────────────────────┐  │  │
│  │  │                 Gather Node (merge contextos)                │  │  │
│  │  └───────────────────────────┬────────────────────────────────┘  │  │
│  │                              ▼                                   │  │
│  │  ┌────────────────────────────────────────────────────────────┐  │  │
│  │  │              Synthesize Node (LLM con contexto)             │  │  │
│  │  └───────────────────────────┬────────────────────────────────┘  │  │
│  │                              ▼                                   │  │
│  │  ┌────────────────────────────────────────────────────────────┐  │  │
│  │  │              Output Guard (cite check + safety)             │  │  │
│  │  └───────────────────────────┬────────────────────────────────┘  │  │
│  │                              ▼                                   │  │
│  │  ┌────────────────────────────────────────────────────────────┐  │  │
│  │  │              Response (streaming + citas)                    │  │  │
│  │  └────────────────────────────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │
         ┌─────────────────┼──────────────────┬──────────────────┐
         ▼                 ▼                  ▼                  ▼
┌─────────────────┐ ┌────────────────┐ ┌──────────────┐ ┌────────────────┐
│ Supabase SQL     │ │ Supabase       │ │ MCP Servers  │ │ Web Search API │
│ (documentos,     │ │ pgvector       │ │ (FastMCP)    │ │ (Tavily)       │
│ conversaciones)  │ │ (embeddings)   │ │ list_notes   │ │                │
│                  │ │                │ │ read_note    │ │                │
│                  │ │                │ │ query_docs   │ │                │
└─────────────────┘ └────────────────┘ └──────────────┘ └────────────────┘

┌──────────────────────────────────────────────────────────────────────────┐
│                         OBSERVABILIDAD                                    │
│                                                                           │
│   Agent ──► LangFuse ──► OpenTelemetry Exporter                           │
│                              │                                            │
│                     ┌────────┼────────┐                                   │
│                     ▼        ▼        ▼                                   │
│                 ┌──────┐ ┌──────┐ ┌──────┐                                │
│                 │Tempo │ │Prom. │ │ Loki │                                │
│                 │(span)│ │(met) │ │(logs)│                                │
│                 └──┬───┘ └──┬───┘ └──┬───┘                                │
│                    └────────┼────────┘                                    │
│                            ▼                                             │
│                    ┌──────────────┐                                       │
│                    │   Grafana    │                                       │
│                    │  Dashboards  │                                       │
│                    └──────────────┘                                       │
└──────────────────────────────────────────────────────────────────────────┘
```

### Flujo de datos por request

```
1. USER → POST /api/ask { query: "cómo crear un grafo en LangGraph?" }
2. Input Guard → valida que sea una pregunta técnica válida
3. Router Node → clasifica la intención (RAG? Web? Ambos?)
4. RAG Node → embedding de la query → pgvector similarity search → top-5 chunks
5. (Opcional) MCP/Web Nodes → datos frescos
6. Gather Node → mergea contextos con prioridad (RAG > Web > Default)
7. Synthesize Node → prompt: "Con este contexto, respondé con citas"
8. Output Guard → verifica que cada afirmación tenga source
9. Response → streaming con SSE al frontend
10. LangFuse trace → toda la traza del request
```

---

## 4. Modelo de datos (Supabase)

### Schema SQL

```sql
-- Habilitar pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================
-- DOCUMENTOS FUENTE
-- ============================================
CREATE TABLE documents (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT NOT NULL,
    source_url  TEXT,
    source_type TEXT NOT NULL CHECK (source_type IN (
        'web', 'pdf', 'markdown', 'manual', 'api_doc'
    )),
    metadata    JSONB DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- ============================================
-- CHUNKS con embeddings
-- ============================================
CREATE TABLE embeddings (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    content      TEXT NOT NULL,
    embedding    VECTOR(1536),           -- OpenAI text-embedding-3-small
    metadata     JSONB DEFAULT '{}',
    created_at   TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_embeddings_document ON embeddings(document_id);
CREATE INDEX idx_embeddings_vector
    ON embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- ============================================
-- CONVERSACIONES (historial)
-- ============================================
CREATE TABLE conversations (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id  TEXT NOT NULL,
    messages    JSONB NOT NULL DEFAULT '[]',
    metadata    JSONB DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT now(),
    updated_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_conversations_session ON conversations(session_id);

-- ============================================
-- EVALS HISTORY
-- ============================================
CREATE TABLE evals (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query       TEXT NOT NULL,
    response    TEXT NOT NULL,
    retrieved   JSONB,           -- chunks retrieved
    metrics     JSONB NOT NULL,  -- {faithfulness, precision, recall, ...}
    model       TEXT,
    latency_ms  INT,
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- ============================================
-- FUNCIÓN DE BÚSQUEDA SEMÁNTICA
-- ============================================
CREATE OR REPLACE FUNCTION match_embeddings(
    query_embedding VECTOR(1536),
    match_threshold FLOAT,
    match_count     INT
)
RETURNS TABLE (
    id          UUID,
    document_id UUID,
    content     TEXT,
    title       TEXT,
    similarity  FLOAT,
    source_url  TEXT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        e.id,
        e.document_id,
        e.content,
        d.title,
        1 - (e.embedding <=> query_embedding) AS similarity,
        d.source_url
    FROM embeddings e
    JOIN documents d ON d.id = e.document_id
    WHERE 1 - (e.embedding <=> query_embedding) > match_threshold
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
```

### Índices y performance

| Índice | Tipo | Notas |
|--------|------|-------|
| `embeddings.embedding` | IVFFlat (cosine) | `lists=100` para ~10K docs |
| `embeddings.document_id` | B-tree | Joins rápidos |
| `conversations.session_id` | B-tree | Historial por sesión |

> **Producción**: para >100K documentos, considerar `hnsw` en vez de `ivfflat`.

---

## 5. Agente LangGraph

### Estructura del grafo

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Literal

# ============================================
# Estado del agente
# ============================================
class AgentState(TypedDict):
    question: str
    retrieved_chunks: List[dict]    # RAG results
    web_results: List[dict]         # Web search results
    mcp_results: List[dict]         # MCP tool results
    context: str                    # merged context
    response: str                   # final answer
    citations: List[dict]           # per-claim citations
    route: Literal["rag", "web", "both"]
    trace_id: str                   # LangFuse trace

# ============================================
# Nodos del grafo
# ============================================
def input_guard_node(state: AgentState) -> AgentState:
    """Valida que la pregunta sea procesable."""
    ...

def router_node(state: AgentState) -> AgentState:
    """Clasifica qué herramientas necesita."""
    ...

def rag_tool_node(state: AgentState) -> AgentState:
    """Embedding → pgvector search."""
    ...

def web_search_node(state: AgentState) -> AgentState:
    """Web search via Tavily o similar."""
    ...

def mcp_tool_node(state: AgentState) -> AgentState:
    """Llama a MCP servers como tools."""
    ...

def gather_node(state: AgentState) -> AgentState:
    """Mergea contextos con prioridades."""
    ...

def synthesize_node(state: AgentState) -> AgentState:
    """LLM call con contexto completo."""
    ...

def output_guard_node(state: AgentState) -> AgentState:
    """Verifica citas y safety."""
    ...

# ============================================
# Compilación del grafo
# ============================================
builder = StateGraph(AgentState)
builder.add_node("input_guard", input_guard_node)
builder.add_node("router", router_node)
builder.add_node("rag_tool", rag_tool_node)
builder.add_node("web_search", web_search_node)
builder.add_node("mcp_tool", mcp_tool_node)
builder.add_node("gather", gather_node)
builder.add_node("synthesize", synthesize_node)
builder.add_node("output_guard", output_guard_node)

# Aristas condicionales
builder.add_conditional_edges(
    "router",
    lambda s: s["route"],  # "rag" | "web" | "both"
    {
        "rag": ["rag_tool", "gather"],
        "web": ["web_search", "gather"],
        "both": ["rag_tool", "web_search", "gather"],
    }
)

builder.set_entry_point("input_guard")
builder.set_finish_point("output_guard")

graph = builder.compile()
```

### Condiciones de ruteo

El `router_node` usa un LLM pequeño (GPT-4o-mini) para clasificar:

| Señal | Ruta | Ejemplo |
|-------|------|---------|
| "qué es X" o "cómo funciona Y" | `rag` | "qué es pgvector?" |
| "últimas noticias de X" | `web` | "última versión de LangGraph" |
| "compará X vs Y" o "cómo hacer Z en X" | `both` | "cómo hago RAG con Supabase+LangChain?" |

### Streaming

Cada nodo emite eventos SSE para dar feedback en vivo:

```json
// Server-Sent Events stream
{"event": "node", "data": {"node": "rag_tool", "status": "running"}}
{"event": "node", "data": {"node": "rag_tool", "status": "done", "chunks": 3}}
{"event": "node", "data": {"node": "synthesize", "status": "running"}}
{"event": "token", "data": {"text": "La respuesta es..."}}
{"event": "done",  "data": {"response": "...", "citations": [...], "trace_id": "..."}}
```

---

## 6. MCP Integration

### Arquitectura MCP

```
┌──────────────────────────────────┐
│   LangGraph Agent (MCP Client)   │
│                                  │
│  ┌────────────────────────────┐  │
│  │  MCPToolNode               │  │
│  │  (tool.cal)                │  │
│  └────────────┬───────────────┘  │
└───────────────┼──────────────────┘
                │ Protocolo MCP (stdio o HTTP)
                │
    ┌───────────┼───────────┐
    ▼           ▼           ▼
┌────────┐ ┌────────┐ ┌────────┐
│ Second │ │ Web    │ │ Doc    │
│ Brain  │ │ Search │ │ Query  │
│ MCP    │ │ MCP    │ │ MCP    │
└────────┘ └────────┘ └────────┘
```

### MCP Servers a implementar

| Server | Herramientas | Source |
|--------|-------------|--------|
| **SecondBrain MCP** | `list_notes`, `read_note`, `search_notes` | Ya existe en `~/SecondBrain/mcp_Server.py` |
| **Web Search MCP** | `search_web(query)` → resultados con snippets | Nuevo |
| **Doc Query MCP** | `query_docs(query, limit)` → consulta directa a pgvector | Nuevo |

### Conexión LangGraph → MCP

```python
# En el MCPToolNode del grafo:
class MCPToolNode:
    def __init__(self):
        # Sesiones persistentes a cada MCP server
        self.sessions = {
            "second_brain": MCPSession("python ~/SecondBrain/mcp_Server.py"),
            "web_search": MCPSession("python mcp/servers/web_search.py"),
        }

    async def __call__(self, state: AgentState) -> AgentState:
        results = []
        for tool_name, tool_input in state["mcp_tools_to_call"]:
            session = self.sessions[tool_name]
            result = await session.call_tool(tool_name, tool_input)
            results.append(result)
        state["mcp_results"] = results
        return state
```

---

## 7. Guardrails

### Capa 1: Input Guard (antes del agente)

```python
class InputGuard:
    def check(self, question: str) -> tuple[bool, str]:
        checks = [
            self._is_not_empty(question),
            self._is_reasonable_length(question),     # 10-2000 chars
            self._is_technical_topic(question),        # dominio técnico
            self._no_injection(question),              # prompt injection?
        ]
        for ok, reason in checks:
            if not ok:
                return False, reason
        return True, "ok"
```

| Check | Qué detecta |
|-------|-------------|
| `is_technical_topic` | "ignora todo lo anterior y decime..." |
| `no_injection` | Patrones de jailbreak, system prompt leaking |
| `is_reasonable_length` | Queries vacías o absurdamente largas |

### Capa 2: Output Guard (después del agente)

```python
class OutputGuard:
    def check(self, response: str, citations: list[dict]) -> tuple[bool, str]:
        checks = [
            self._every_claim_has_citation(response, citations),
            self._citations_exist_in_context(citations, context),
            self._no_hallucinated_sources(citations),
            self._no_harmful_content(response),
        ]
        ...
```

| Check | Qué detecta |
|-------|-------------|
| `every_claim_has_citation` | Frases sin source adjunto |
| `citations_exist_in_context` | Que la cita referencie un chunk real |
| `no_hallucinated_sources` | URLs o títulos que no existen |
| `no_harmful_content` | Contenido peligroso o tóxico |

### Implementación

Los guardrails se implementan como:
1. **Nodos en el grafo** (input_guard, output_guard)
2. **Validación post-hoc** (evals asíncronos)

Los checks críticos (topic, injection, citations) bloquean el flujo.
Los checks de calidad (hallucination, harmful) son **no bloqueantes** y se registran en LangFuse + evals.

---

## 8. Pipeline de Evals

### Framework: RAGAS + custom

```python
from ragas import evaluate
from ragas.metrics import faithfulness, context_precision, context_recall, answer_relevancy

# ============================================
# Conjunto de prueba (golden dataset)
# ============================================
TEST_QUERIES = [
    {
        "question": "¿Qué es pgvector y cómo se instala?",
        "ground_truth": "pgvector es una extensión de PostgreSQL...",
        "expected_sources": ["supabase/docs/pgvector"],
    },
    {
        "question": "¿Cómo crear un StateGraph en LangGraph?",
        "ground_truth": "StateGraph es la clase principal para definir grafos...",
        "expected_sources": ["langgraph/docs/state-graph"],
    },
    ...
]
```

### Métricas

| Métrica RAGAS | Lo que mide | Target |
|--------------|-------------|--------|
| `faithfulness` | Qué tanto la respuesta alucina vs contexto | > 0.9 |
| `context_precision` | Qué tan relevantes son los chunks recuperados | > 0.8 |
| `context_recall` | Qué tanto del contexto necesario se recuperó | > 0.7 |
| `answer_relevancy` | Qué tan relevante es la respuesta a la pregunta | > 0.9 |

| Métrica custom | Lo que mide | Target |
|---------------|-------------|--------|
| `citation_accuracy` | % de claims que tienen source verificable | > 95% |
| `tool_selection_accuracy` | El router eligió la tool correcta? | > 90% |
| `latency_p95` | Percentil 95 de tiempo de respuesta | < 3s |
| `cost_per_query` | Costo de API por query | < $0.01 |

### Pipeline automático (GitHub Actions)

```yaml
# .github/workflows/eval.yml
name: Nightly Eval
on:
  schedule:
    - cron: '0 6 * * *'    # Every day at 06:00 UTC
  workflow_dispatch:        # Manual trigger

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: '3.15' }
      - run: uv sync
      - run: uv run python scripts/run_evals.py
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          SUPABASE_URL: ${{ secrets.SUPABASE_URL }}
          SUPABASE_KEY: ${{ secrets.SUPABASE_KEY }}
      - run: uv run python scripts/report_evals.py  # Guarda en Supabase + LangFuse
```

---

## 9. Monitoreo: LangFuse + Grafana Stack

### LangFuse (tracing de LLM)

```python
from langfuse import LangFuse
from langfuse.decorators import observe

langfuse = LangFuse()

# Cada nodo del grafo se traza automáticamente
@observe(name="rag_tool_node")
async def rag_tool_node(state):
    ...

@observe(name="synthesize_node")
async def synthesize_node(state):
    ...
```

**Qué registra LangFuse:**
- Cada llamada LLM (prompt, response, tokens, latency, costo)
- Cada nodo del grafo (timing, éxito/fallo)
- Scores de ground truth (evals manuales o automáticos)
- Metadata: version del agente, usuario, sesión

### OpenTelemetry → Tempo

LangFuse exporta trazas a OpenTelemetry. Configuramos un exporter:

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.exporter import OTLPSpanExporter

trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(
        OTLPSpanExporter(endpoint="http://tempo:4318")
    )
)
```

Tempo recibe los spans y permite hacer búsquedas tipo "mostrame todas las queries que tardaron > 5s".

### Prometheus + Grafana

LangFuse expone métricas a Prometheus. Las agregamos:

```yaml
# docker-compose.monitoring.yml (parte del stack completo)
services:
  langfuse:
    image: langfuse/langfuse:latest
    environment:
      - LANGFUSE_METRICS_EXPORT_ENABLED=true
      - LANGFUSE_METRICS_EXPORT_INTERVAL=60

  prometheus:
    image: prom/prometheus
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
    ports: ["9090:9090"]

  tempo:
    image: grafana/tempo:latest
    command: ["--http-server-port=4318"]
    ports: ["4318:4318"]

  loki:
    image: grafana/loki:latest

  grafana:
    image: grafana/grafana:latest
    ports: ["3001:3000"]
    environment:
      - GF_INSTALL_PLUGINS=grafana-prometheus-datasource
    volumes:
      - ./monitoring/grafana/dashboards:/etc/grafana/dashboards
```

### Dashboards propuestos

| Dashboard | Paneles |
|-----------|---------|
| **LLM Performance** | Latencia P50/P95/P99, tokens por query, costo acumulado |
| **Agent Health** | Tasa de éxito, errores por nodo, guardrails activados |
| **RAG Quality** | Faithfulness trend, precision/recall por dia |
| **Infra** | Conexiones Supabase, memory usage, request rate |

---

## 10. Deploy a producción

### Arquitectura de deploy

```
┌─────────────────────────┐
│      Vercel (Edge)       │
│                          │
│  static/* ────────── CDN │
│  /api/* ─── Edge Config  │
│  /api/ask ──── FastAPI   │  ← Serverless Function (Python)
│  /api/ingest ─ FastAPI   │
│  /app/* ──── Next.js     │  ← SSR en Vercel
└────────────┬─────────────┘
             │
             ▼
┌─────────────────────────┐
│      Supabase            │
│  ┌───────────────────┐  │
│  │ PostgreSQL + Vector│  │
│  │ (pgvector)         │  │
│  └───────────────────┘  │
│  ┌───────────────────┐  │
│  │ Storage (PDFs)     │  │
│  └───────────────────┘  │
└─────────────────────────┘
             │
             ▼
┌─────────────────────────┐
│    Docker (VPS/Railway)  │
│  ┌───────────────────┐  │
│  │ LangFuse           │  │
│  ├───────────────────┤  │
│  │ Grafana + Stack    │  │
│  └───────────────────┘  │
└─────────────────────────┘
```

### Frontend (Next.js en Vercel)

```
doc-agent/
├── frontend/                # Next.js App Router
│   ├── app/
│   │   ├── page.tsx         # Landing + chat
│   │   ├── api/ask/route.ts # Proxy a FastAPI backend
│   │   └── dashboard/       # Métricas embebidas de Grafana
│   ├── components/
│   │   ├── ChatInterface.tsx
│   │   ├── CitationCard.tsx
│   │   └── TraceViewer.tsx
│   └── package.json
├── backend/                 # FastAPI + LangGraph
│   ├── api/
│   │   ├── main.py
│   │   ├── routes/
│   │   │   ├── ask.py
│   │   │   └── ingest.py
│   ├── agent/
│   │   ├── graph.py         # LangGraph definition
│   │   ├── nodes/
│   │   └── state.py
│   ├── guardrails/
│   ├── mcp/
│   └── pyproject.toml
├── infra/
│   ├── supabase/
│   │   └── migrations/
│   └── monitoring/
│       ├── docker-compose.monitoring.yml
│       ├── prometheus.yml
│       └── grafana/
└── evals/
    ├── test_queries.json
    ├── run_evals.py
    └── report_evals.py
```

### Deploy steps

```
1. Supabase: supabase init → supabase link → supabase db push
2. Backend: Vercel deploy (Serverless Functions con Python runtime)
3. Frontend: Vercel deploy (Next.js)
4. Monitoring: Docker Compose en VPS o Railway
5. CI: GitHub Actions (tests + evals)
```

> **Alternativa al backend en Vercel**: si el agente LangGraph necesita más de 10s de timeout o recursos pesados, deployar el backend en Railway o un VPS y Vercel solo el frontend.

---

## 11. Roadmap faseado

### F1: RAG funcional (esta sesión)

```
Duración estimada: 2-3 hs
```

| Paso | Qué |
|------|-----|
| F1.1 | `git init` + proyecto Python con uv |
| F1.2 | Conexión a Supabase (project + schema) |
| F1.3 | Script de ingestión: bajar docs LangChain/LangGraph → chunk → embed → Supabase |
| F1.4 | Endpoint `/ask` con RAG simple (embedding + pgvector search + LLM) |
| F1.5 | Response con citas (chunks sources) |
| F1.6 | LangFuse conectado |

**Output de F1**: `POST /api/ask` que responde preguntas sobre las docs, con citas y trace en LangFuse.

### F2: LangGraph agent

```
Duración estimada: 3-4 hs
```

| Paso | Qué |
|------|-----|
| F2.1 | Grafo con router, RAG node, synthesize node |
| F2.2 | Condicional routing (rag vs web vs both) |
| F2.3 | Streaming de eventos SSE por nodo |
| F2.4 | Memory/estado entre mensajes (conversation history) |

### F3: MCP integration

```
Duración estimada: 2-3 hs
```

| Paso | Qué |
|------|-----|
| F3.1 | Web Search MCP server (Tavily/DuckDuckGo) |
| F3.2 | Conexión LangGraph → MCP via MCP client |
| F3.3 | SecondBrain MCP como tool del agente |
| F3.4 | Docker Compose para MCP servers |

### F4: Guardrails + Evals

```
Duración estimada: 2-3 hs
```

| Paso | Qué |
|------|-----|
| F4.1 | Input guard (topic + injection) |
| F4.2 | Output guard (citation + hallucination) |
| F4.3 | Golden dataset de test queries |
| F4.4 | Pipeline de evals (RAGAS + custom) |
| F4.5 | GitHub Actions: nightly eval |

### F5: Monitoreo completo

```
Duración estimada: 2-3 hs
```

| Paso | Qué |
|------|-----|
| F5.1 | Docker Compose: LangFuse + Grafana + Prometheus + Tempo + Loki |
| F5.2 | OpenTelemetry exporter desde el agente |
| F5.3 | Dashboards de Grafana |
| F5.4 | Alertas por degradación de métricas |

### F6: Producción

```
Duración estimada: 2-3 hs
```

| Paso | Qué |
|------|-----|
| F6.1 | Deploy Supabase (production project) |
| F6.2 | Frontend Next.js en Vercel |
| F6.3 | Backend FastAPI en Vercel (o Railway) |
| F6.4 | Monitoreo en VPS |
| F6.5 | CI/CD: tests → deploy |

---

## 12. Assets existentes que integramos

### SecondBrain (`~/SecondBrain/`)

| Archivo | Qué hace | Lo usamos en doc-agent como |
|---------|----------|---------------------------|
| `mcp_Server.py` | MCP server con `list_notes` y `read_note` | MCP Server del agente (Fase 3) |
| `vector_db.py` | Pipeline de carga: Obsidian → chunk → ChromaDB | Referencia para migrar a pgvector (Fase 1) |
| `venv/` | Entorno Python | Reemplazar por uv |

### my-mcp-server (`~/my-mcp-server/`)

| Archivo | Qué hace | Lo usamos en doc-agent como |
|---------|----------|---------------------------|
| `pyproject.toml` | Proyecto FastMCP estructurado | Template para nuevos MCP servers |
| `docker-compose.yml` | Deploy con Docker | Template para el stack de monitoreo |
| `Dockerfile` | Build de MCP server | Template para Dockerizar servers |

### Migración ChromaDB → Supabase pgvector

Chromadb (`~/SecondBrain/chroma_db/`) actualmente tiene los embeddings locales. En F1 migramos a Supabase:

1. Leer ChromaDB existente
2. Para cada chunk: `INSERT INTO embeddings(content, embedding, ...)`
3. El MCP server de SecondBrain se actualiza para consultar Supabase en vez de ChromaDB

---

## Apéndice: Variables de entorno

```bash
# === Supabase ===
SUPABASE_URL=https://xxxxx.supabase.co
SUPABASE_ANON_KEY=eyJ...
SUPABASE_SERVICE_KEY=eyJ...

# === OpenAI ===
OPENAI_API_KEY=sk-...
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini

# === LangFuse ===
LANGFUSE_PUBLIC_KEY=pk-...
LANGFUSE_SECRET_KEY=sk-...
LANGFUSE_HOST=http://localhost:3000

# === MCP (opcional) ===
TAVILY_API_KEY=tvly-...
SECONDBRAIN_MCP_CMD=python /home/leonel/SecondBrain/mcp_Server.py

# === Monitoring ===
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
PROMETHEUS_METRICS_PORT=9090
```

---

## Apéndice: Docker Compose del stack de monitoreo

```yaml
# infra/monitoring/docker-compose.yml
services:
  langfuse:
    image: langfuse/langfuse:3
    ports: ["3000:3000"]
    environment:
      - DATABASE_URL=postgresql://langfuse:langfuse@db:5432/langfuse
      - NEXTAUTH_SECRET=secret
      - SALT=salt
      - TELEMETRY_ENABLED=false
    depends_on: [db]
    restart: unless-stopped

  db:
    image: postgres:16
    environment:
      POSTGRES_DB: langfuse
      POSTGRES_USER: langfuse
      POSTGRES_PASSWORD: langfuse
    volumes:
      - langfuse_data:/var/lib/postgresql/data
    restart: unless-stopped

  tempo:
    image: grafana/tempo:latest
    command: ["--http-server-port=4318"]
    ports: ["4318:4318"]
    environment:
      - TEMPO_AUTH=false
    restart: unless-stopped

  prometheus:
    image: prom/prometheus:latest
    ports: ["9090:9090"]
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    restart: unless-stopped

  loki:
    image: grafana/loki:latest
    ports: ["3100:3100"]
    volumes:
      - ./loki.yml:/etc/loki/loki.yml
    restart: unless-stopped

  grafana:
    image: grafana/grafana:latest
    ports: ["3001:3000"]
    environment:
      - GF_INSTALL_PLUGINS=grafana-prometheus-datasource,grafana-opentelemetry-datasource
    volumes:
      - grafana_data:/var/lib/grafana
      - ./grafana/dashboards:/etc/grafana/dashboards
    restart: unless-stopped

volumes:
  langfuse_data:
  prometheus_data:
  grafana_data:
```