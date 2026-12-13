# LangGraph-Agent: Arquitectura del Sistema

> Asistente de documentación técnica con RAG + LangGraph + MCP + monitoreo completo.
> Proyecto para aprender y llevar a producción con Vercel + Supabase.

> **Documento de diseño inicial.** El estado real del sistema (tecnologías, nodos, guardrails,
> evals, observabilidad y cómo ejecutarlo) está en el [README](README.md). Diferencias principales
> respecto a este diseño:
>
> | Diseño original | Implementación actual |
> |---|---|
> | Nodo `mcp_tool` separado | No existe: la herramienta MCP (`web_search`) se invoca desde el nodo `web_search` |
> | Búsqueda web con Tavily | DuckDuckGo, vía un servidor MCP propio |
> | `POST /api/ask` con streaming | `POST /api/ask` (JSON) y `POST /api/ask/stream` (SSE) |
> | Python 3.15 | Python ≥ 3.12 |
> | Citas solo de RAG | Las fuentes web también se numeran y devuelven como citas (`kind: "web"`) |
> | Frontend en Vercel | Next.js 15 en `frontend/`, con proxy `/api/chat` hacia FastAPI |
> | LangFuse self-host | LangFuse Cloud |
> | Índice `ivfflat` | Índice `hnsw`, ingesta idempotente |
>
> La sección [Estado actual](#estado-actual-grafo-y-streaming) sí refleja el código. Las secciones 1 a 12 y sus
> bloques de código son el **diseño original** (histórico), salvo la 9 y el apéndice de variables, ya actualizados.

---

## Estado actual: grafo y streaming

El grafo (`backend/agent/graph.py`) se compila **sin checkpointer**: cada corrida recibe un estado inicial completo y la memoria entre turnos vive en la tabla `conversations`. Cada nodo va envuelto en un span `node.<nombre>`.

```mermaid
flowchart TD
    S([START]) --> IG[input_guard]
    IG -- bloqueada --> E([END])
    IG -- pass --> R[router]
    R -- rag / both --> RAG[rag_tool]
    R -- web / both --> WEB[web_search MCP]
    RAG --> G[gather: contexto y citas]
    WEB --> G
    G --> SY[synthesize]
    SY --> OG[output_guard]
    OG --> E
```

En `POST /api/ask/stream`, el grafo corre una sola vez, en una tarea con cola (`backend/agent/stream.py`):

```mermaid
sequenceDiagram
    participant C as Cliente
    participant G as stream_agent_events
    participant Q as asyncio.Queue
    participant T as tarea _run_graph
    C->>G: request SSE
    G->>T: create_task
    T->>Q: node_start / token / node_end
    Q-->>G: get()
    G-->>C: SSE
    T->>T: estado final (on_chain_end raíz) y save_exchange
    T->>Q: done (o error) y None
    Note over G,T: si el cliente se desconecta, G cancela T y la espera
```

Con `OUTPUT_GUARD_MODE=verify` no se encolan eventos `token`.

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
| Lenguaje | **Python ≥ 3.12** | LangChain/LangGraph son Python nativos |
| Framework API | **FastAPI** | Ya lo tenés, async nativo |
| Orquestación | **LangGraph** | Grafos de estado para agentes |
| RAG Vector Store | **Supabase + pgvector** | Producción real, sin vendor lock |
| Embeddings | **OpenAI text-embedding-3-small** | 1536 dims, balance calidad/costo |
| LLM | **GPT-4o-mini** (dev) / **GPT-4o** (prod) |
| Frontend | **Next.js (App Router)** → Vercel |
| MCP | **SDK `mcp`** | Servidor de búsqueda web (DuckDuckGo) lanzado por stdio |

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
│  │  │ (pgvector)     │ │ (MCP client) │ │ (DuckDuckGo)   │          │  │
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
│ (documentos,     │ │ pgvector       │ │ (SDK mcp)    │ │ (DuckDuckGo)   │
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
| **Web Search MCP** | `search_web(query)` → resultados con snippets | Nuevo |
| **Doc Query MCP** | `query_docs(query, limit)` → consulta directa a pgvector | Nuevo |

### Conexión LangGraph → MCP

```python
# En el MCPToolNode del grafo:
class MCPToolNode:
    def __init__(self):
        # Sesiones persistentes a cada MCP server
        self.sessions = {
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
        with: { python-version: '3.12' }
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

Estado actual (el detalle está en la [guía](doc/guia-tecnologias.md#7-monitoreo-y-observabilidad)):

```
agent.run + node.* + llamadas al LLM (OpenTelemetry, un solo TracerProvider)
   ├──► Tempo (OTLP :4317), además de los spans HTTP
   └──► LangFuse Cloud (solo lo del agente)
GET /metrics ──► Prometheus (puerto local 9091)
logs JSON con trace_id ──► Loki
Grafana (:3001): visión general, trazas, logs y LLM (API de LangFuse)
```

Los servicios locales están en `docker-compose.monitoring.yml`: Grafana, Prometheus, Tempo y Loki.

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
langgraph-agent/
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
1. Supabase: supabase init → supabase link → supabase db push --remote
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
| F3.3 | Docker Compose para MCP servers |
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

### my-mcp-server (`~/my-mcp-server/`)

| Archivo | Qué hace | Lo usamos en langgraph-agent como |
|---------|----------|---------------------------|
| `pyproject.toml` | Proyecto FastMCP estructurado | Template para nuevos MCP servers |
| `docker-compose.yml` | Deploy con Docker | Template para el stack de monitoreo |
| `Dockerfile` | Build de MCP server | Template para Dockerizar servers |

---

## Apéndice: Variables de entorno

La lista vigente, comentada, está en [.env.template](.env.template). El stack de monitoreo está en
[docker-compose.monitoring.yml](docker-compose.monitoring.yml).
