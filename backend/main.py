"""FastAPI app — Agente RAG con LangGraph + streaming SSE."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.agent import ask as agent_ask, AgentResult
from backend.agent.graph import agent
from backend.agent.state import AgentState
from backend.agent.stream import stream_agent_events
from backend.memory import load_history
from backend.tracing import init_langfuse
from backend.otel import init_tracing, instrument_fastapi
from backend.mcp.client import init_mcp, shutdown_mcp
from backend.metrics import setup_metrics
from backend.logging_setup import init_logging, shutdown_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_logging()

    # Tracing (OTel + LangFuse)
    init_tracing()
    instrument_fastapi(app)
    init_langfuse()

    # MCP
    await init_mcp()
    yield
    await shutdown_mcp()
    shutdown_logging()


app = FastAPI(
    title="LangGraph-Agent API",
    version="0.2.0",
    description="Agente RAG con LangGraph sobre documentación técnica.",
    lifespan=lifespan,
)

setup_metrics(app)  # GET /metrics (Prometheus)


# ── Schemas ──────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(min_length=10, max_length=2000)
    session_id: str | None = Field(
        default=None,
        description="ID de sesión para mantener historial de conversación",
    )


class Citation(BaseModel):
    index: int
    title: str
    source_url: str
    snippet: str
    similarity: float | None = None  # None en fuentes web
    kind: str = "doc"  # "doc" (RAG) | "web"


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    route: str = "rag"
    route_reason: str = ""
    session_id: str | None = None


# ── Endpoints ────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/ask", response_model=AskResponse)
async def ask_endpoint(req: AskRequest) -> AskResponse:
    """Agente RAG (sin streaming)."""
    try:
        result: AgentResult = await agent_ask(
            question=req.question,
            session_id=req.session_id,
        )
        return AskResponse(
            answer=result.answer,
            citations=[Citation(**c) for c in result.citations],
            route=result.route,
            route_reason=result.route_reason,
            session_id=req.session_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/ask/stream")
async def ask_stream_endpoint(req: AskRequest):
    """Agente RAG con streaming SSE.

    Eventos:
      event: node_start  → {node, label}
      event: node_end    → {node, label}
      event: token       → {text}
      event: done        → {response, route, citations}
      event: error       → {message}
    """
    # Cargar historial
    history = []
    if req.session_id:
        history = await load_history(req.session_id)

    initial_state: AgentState = {
        "question": req.question,
        "session_id": req.session_id,
        "guard_blocked": False,
        "guard_reason": None,
        "guard_verdict": None,
        "route": None,
        "route_reason": None,
        "retrieved_chunks": [],
        "web_results": [],
        "context": "",
        "conversation_history": history,
        "response": "",
        "citations": [],
        "hallucination_warning": None,
        "trace_id": None,
    }

    config = {"configurable": {"thread_id": req.session_id or "default"}}

    return StreamingResponse(
        stream_agent_events(agent, initial_state, config),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )