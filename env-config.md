# Variables de entorno — langgraph-agent

Creá un archivo `.env` en la raíz del proyecto con estas variables:

```env
# === Supabase (service_role key) ===
SUPABASE_URL=
SUPABASE_SERVICE_KEY=

# === OpenRouter ===
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-small
OPENROUTER_CHAT_MODEL=openai/gpt-4o-mini

# === Evals (opcional) ===
# Modelo juez de RAGAS, distinto del generador. Vacío: anthropic/claude-haiku-5.5
EVAL_JUDGE_MODEL=

# === Guardrails (opcional) ===
# annotate (default) o verify (no muestra texto hasta que el output guard termina).
# Un valor inválido usa annotate.
OUTPUT_GUARD_MODE=annotate

# === LangFuse (opcional) ===
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://us.cloud.langfuse.com

# === Grafana (la contraseña es requerida solo para docker-compose.monitoring.yml) ===
GRAFANA_ADMIN_PASSWORD=
# Usuario; por defecto admin
# GRAFANA_ADMIN_USER=admin

# === Observabilidad local (opcional) ===
# Trazas a Tempo; desactivado si está vacío
# OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
# Nombre del servicio en las trazas y etiqueta job en Loki; por defecto langgraph-agent
# OTEL_SERVICE_NAME=langgraph-agent
# Logs a Loki; desactivado si está vacío
# LOKI_URL=http://localhost:3100

# === MCP (opcional) ===
# Vacío: web-search corre como subproceso (stdio). Con URL: streamable HTTP.
# MCP_WEB_SEARCH_URL=http://localhost:8100/mcp
```

El archivo `.env` está en `.gitignore` y **no se sube al repo**.

Con LangFuse y OTLP activos a la vez, los prompts y las respuestas también llegan a Tempo.
