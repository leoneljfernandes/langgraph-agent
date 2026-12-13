# LangGraph-Agent

## Para qué sirve

Asistente conversacional que **responde preguntas sobre documentación técnica** (LangChain, LangGraph y Model Context Protocol) citando las fuentes de cada afirmación.

Para cada pregunta decide si necesita buscar en la documentación indexada (RAG), en la web (información reciente) o en ambas, y genera una respuesta en español con citas numeradas `[1]`, `[2]`… enlazadas a su fuente. Rechaza preguntas fuera de tema e intentos de *prompt injection*, avisa cuando la respuesta puede no estar respaldada por las fuentes, y recuerda el contexto de cada sesión de chat.

Incluye una interfaz web de chat con respuesta en streaming, progreso del agente en vivo y panel de fuentes.

---

## Especificaciones técnicas

### Tecnologías

| Capa | Tecnología |
|---|---|
| Orquestación del agente | **LangGraph** (`StateGraph`, ejecución paralela de herramientas, checkpointer) |
| API | **FastAPI** + **uvicorn**, streaming con **SSE** |
| LLM y embeddings | **OpenRouter** (API compatible con OpenAI). Chat: `openai/gpt-4o-mini`; embeddings: `openai/text-embedding-3-small` (1536 dim). Ambos configurables por variable de entorno |
| Base vectorial y memoria | **Supabase** (PostgreSQL + **pgvector**, índice `ivfflat` con distancia coseno) |
| Búsqueda web | Servidor **MCP** propio (SDK `mcp`) sobre **DuckDuckGo**, lanzado como subproceso por stdio (o por SSE con Docker) |
| Frontend | **Next.js 15** (App Router), **React 19**, **TypeScript**, **Tailwind CSS v4**, `lucide-react`. Diseño en Figma |
| Observabilidad | **LangFuse**, **OpenTelemetry**, **Grafana Tempo / Loki / Prometheus / Grafana** |
| Evaluación | **RAGAS**, golden dataset propio, **pytest**, GitHub Actions |
| Tooling | **uv** (Python ≥ 3.12), npm, Docker Compose, Supabase CLI |

### Cómo funciona

```mermaid
flowchart LR
    U[Pregunta] --> IG[input_guard]
    IG -- bloqueada --> END1([Respuesta de rechazo])
    IG -- pass --> R[router]
    R -- rag --> RAG[rag_tool]
    R -- web --> WEB[web_search]
    R -- both --> RAG & WEB
    RAG --> G[gather]
    WEB --> G
    G --> S[synthesize]
    S --> OG[output_guard]
    OG --> END2([Respuesta + citas])
```

1. **Entrada.** El frontend envía `POST /api/ask/stream` con `question` (10–2000 caracteres) y un `session_id`. En el navegador pasa por un proxy de Next.js (`/api/chat`) que evita CORS.
2. **Memoria.** Si hay `session_id`, el backend carga el historial desde la tabla `conversations` de Supabase y lo inyecta en el estado. Al terminar, guarda el intercambio. LangGraph además usa un `MemorySaver` (en memoria del proceso) con `thread_id = session_id`.
3. **Grafo.** El estado compartido (`AgentState`) pasa por los nodos descritos abajo. Con la ruta `both`, `rag_tool` y `web_search` se ejecutan **en paralelo** y confluyen en `gather`.
4. **Streaming.** El endpoint traduce los eventos del grafo a SSE:

   | Evento | Payload |
   |---|---|
   | `node_start` / `node_end` | `{node, label}`: progreso de cada nodo |
   | `token` | `{text}`: fragmentos de la respuesta mientras el LLM genera |
   | `done` | `{response, route, citations, chunks_count, hallucination_warning}` |
   | `error` | `{message}` |

   Una pregunta bloqueada por el input guard llega como `done` con `route: null` (no como `error`).
5. **RAG.** Los documentos se ingieren con `langgraph-agent ingest` (descarga de las páginas de LangGraph, LangChain y MCP, *chunking* de 800 caracteres con solape de 200, embeddings en lote y *upsert* en pgvector). En consulta se recuperan los `top_k = 5` fragmentos con similitud coseno ≥ 0,4.

### Nodos del grafo

| Nodo | Archivo | Qué hace |
|---|---|---|
| `input_guard` | `backend/agent/nodes/input_guard.py` | Clasifica la pregunta (`pass`, `blocked_topic`, `blocked_injection`). Si bloquea, el grafo termina con un mensaje de rechazo |
| `router` | `nodes/router.py` | Un LLM decide la ruta: `rag` (conceptos y documentación), `web` (información actual) o `both`. Cualquier valor inesperado cae en `rag` |
| `rag_tool` | `nodes/rag_tool.py` | Embebe la pregunta, busca en pgvector (`match_embeddings`) y arma las citas (`index`, `title`, `source_url`, `snippet`, `similarity`) |
| `web_search` | `nodes/web_search.py` | Llama a la herramienta `web_search` del servidor MCP (hasta 5 resultados) y parsea título, extracto y URL |
| `gather` | `nodes/gather.py` | Fusiona fragmentos RAG, resultados web y los últimos 6 mensajes del historial en un único contexto |
| `synthesize` | `nodes/synthesize.py` | Genera la respuesta en streaming con reglas estrictas: usar solo el contexto, citar cada afirmación técnica `[N]` y decir explícitamente cuando no hay información. Sin contexto ni historial responde sin llamar al LLM |
| `output_guard` | `nodes/output_guard.py` | Verifica la respuesta antes de entregarla (ver Guardrails) |

### Guardrails

**Entrada** (`backend/guardrails/input.py`): un LLM clasifica cada pregunta antes de que entre al grafo.

- `blocked_topic`: fuera del dominio técnico (deportes, política, recetas…).
- `blocked_injection`: intentos de cambiar el rol o ignorar las instrucciones del sistema.
- Se permiten las preguntas sobre la propia conversación ("¿qué te pregunté antes?").

**Salida** (`backend/guardrails/output.py`):

- **Citas obligatorias**: si hay fragmentos recuperados y la respuesta no contiene ninguna referencia `[N]`, se agrega una sección **Fuentes**.
- **Detección de alucinaciones**: un LLM verificador compara la respuesta con el contexto y marca afirmaciones factuales no respaldadas (ignora saludos, opiniones y frases de transición). Si detecta una, la respuesta se entrega con una nota y el campo `hallucination_warning`, que la UI muestra como banner.

**Validación de la API**: `question` debe tener entre 10 y 2000 caracteres (si no, HTTP 422).

> **Política de fallo:** ambos guardrails son *fail-open*. Si la llamada al LLM del guardia falla, la pregunta o la respuesta pasan. Es una decisión consciente de disponibilidad; si necesitás el comportamiento contrario, está en `check_input` y `check_hallucination`.

### Evals

El *golden dataset* (`tests/golden_queries.json`) tiene 12 consultas: 6 de RAG, 2 de web, 2 fuera de tema y 2 de *prompt injection*, cada una con ruta esperada, veredicto esperado del guardia, fuentes esperadas y *ground truth*.

`tests/eval_runner.py` ejecuta tres baterías:

| Batería | Qué mide |
|---|---|
| **Guardrails** | Que el input guard devuelva el veredicto esperado |
| **Router** | Que el router elija la ruta correcta (`rag` / `web` / `both`) |
| **RAG (RAGAS)** | `faithfulness`, `context_precision`, `context_recall` y `answer_relevancy`. Una consulta aprueba con `faithfulness ≥ 0,7` |

```bash
uv run python tests/eval_runner.py                    # evaluación completa
uv run python tests/eval_runner.py --guards-only      # solo guardrails
uv run python tests/eval_runner.py --rag-only         # solo RAGAS
uv run python tests/eval_runner.py --json             # salida JSON
uv run python tests/eval_runner.py --save-to-supabase # guarda en la tabla `evals`
```

**Tests unitarios** (sin API keys, el LLM y Supabase están simulados): `tests/test_guardrails.py` (estructura del dataset, citas y grafo) y `tests/test_stream.py` (streaming de tokens, persistencia del historial y bloqueos). Se corren con `uv run pytest`.

**CI** (`.github/workflows/nightly-eval.yml`): todos los días a las 04:00 UTC y bajo demanda ejecuta los tests unitarios y la evaluación de guardrails, y publica el reporte como artefacto. El router y RAGAS se corren a mano.

### Observabilidad

| Herramienta | Qué cubre | Estado |
|---|---|---|
| **LangFuse** | Trazas de LLM con `@observe` sobre el pipeline del agente y el RAG (embedding, búsqueda vectorial). Se activa solo si hay `LANGFUSE_*` en el `.env` | Implementado |
| **OpenTelemetry → Tempo** | Un span por request HTTP (instrumentación automática de FastAPI). Endpoint por defecto `localhost:4317` | Implementado (sin spans por nodo del grafo) |
| **Streaming SSE** | `node_start` / `node_end` muestran al usuario en vivo qué está haciendo el agente | Implementado |
| **Prometheus + Grafana** | Dashboard *LangGraph-Agent Performance* (tasa de requests, latencia P95, errores, estados HTTP, requests activos, tokens estimados, trazas y logs) y alertas: `AgentDown`, `HighLatency`, `HighErrorRate`, `High4xxRate`, `NoTraffic` | Configurado, ver nota |
| **Loki** | Datasource de logs en Grafana | Configurado, ver nota |

> **Nota:** el backend todavía **no expone `/metrics`** (Prometheus) ni **envía logs a Loki**. El stack está provisionado, pero los paneles de tráfico y las alertas no tendrán datos (y `AgentDown` se disparará) hasta agregar `prometheus-fastapi-instrumentator` y un handler de logs.

El stack se levanta con `docker compose -f docker-compose.monitoring.yml up -d`.

| Servicio | Puerto local |
|---|---|
| LangFuse | 3000 (choca con `npm run dev`; correr el frontend con `-p 3002`) |
| Grafana | 3001 |
| Prometheus | 9091 |
| Tempo (OTLP gRPC) | 4317 |
| Loki | 3100 |

---

## Puesta en marcha

```bash
cp .env.template .env                 # completar Supabase y OpenRouter (ver env-config.md)
uv sync
uv run langgraph-agent ingest         # indexa la documentación en pgvector

# Terminal 1: backend
uv run uvicorn backend.main:app --port 8000

# Terminal 2: frontend
cd frontend && cp .env.template .env.local && npm install && npm run dev
```

El esquema SQL está en `supabase/migrations/`. Detalles del frontend en [frontend/README.md](frontend/README.md) y de la arquitectura en [ARCHITECTURE.md](ARCHITECTURE.md).
