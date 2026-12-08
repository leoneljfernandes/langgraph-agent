#!/usr/bin/env bash
# setup_supabase_env.sh — escribe el .env template con OpenRouter + Supabase
# Ejecutar: bash setup_supabase_env.sh (después de editar las claves)

ENV_FILE=".env"

cat > "$ENV_FILE" << "ENVEOF"
# langgraph-agent — variables de entorno
SUPABASE_URL=https://tu-proyecto.supabase.co
SUPABASE_SERVICE_KEY=tu-service-role-key
OPENROUTER_API_KEY=tu-openrouter-api-key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-small
OPENROUTER_CHAT_MODEL=openai/gpt-4o-mini
ENVEOF

chmod 600 "$ENV_FILE"
echo "✅ .env template creado. Editá las claves antes de usar."
