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

# === LangFuse (opcional) ===
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://us.cloud.langfuse.com

# === Grafana (requerida solo para docker-compose.monitoring.yml) ===
GRAFANA_ADMIN_PASSWORD=
```

El archivo `.env` está en `.gitignore` y **no se sube al repo**.