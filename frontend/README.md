# LangGraph-Agent — frontend

Chat en Next.js 15 (App Router) + Tailwind v4 para el agente de `backend/`.
Diseño: archivo de Figma "LangGraph-Agent UI" (tokens en `app/globals.css`).

## Correr en local

```bash
# 1. Backend (desde la raíz del repo, con .env configurado — ver env-config.md)
uv run uvicorn backend.main:app --port 8000

# 2. Frontend
cd frontend
cp .env.template .env.local   # BACKEND_URL=http://localhost:8000
npm install
npm run dev                    # http://localhost:3000
```

## Cómo se conecta al backend

`lib/api.ts` hace `POST /api/chat` (proxy en `app/api/chat/route.ts`) → `POST {BACKEND_URL}/api/ask/stream`
y lee el stream SSE con `fetch` (EventSource no admite POST). El proxy evita CORS y mantiene la URL
del backend fuera del navegador.

Para ir directo, definí `NEXT_PUBLIC_API_URL` y agregá `CORSMiddleware` en `backend/main.py`.

Eventos SSE: `node_start`, `node_end`, `token`, `done`, `error`. Casos a tener en cuenta:

- Pregunta bloqueada por el input guard → llega como `done` con `route: null` (se muestra como banner de guardrail).
- `done.hallucination_warning` → banner de advertencia bajo la respuesta.
- `citations[].kind` es `"doc"` (RAG, con `similarity`) o `"web"` (sin `similarity`; la tarjeta muestra la etiqueta Web).
- La pregunta debe tener entre 10 y 2000 caracteres (el backend responde 422 si no).

## Sesiones

El historial de la barra lateral vive en `localStorage` (`lib/sessions.ts`); el `session_id` se envía al backend,
que guarda y recupera el contexto de la conversación en Supabase.

## Scripts

`npm run dev` · `npm run build` · `npm run lint` · `npx tsc --noEmit` · `npm test` (vitest)
