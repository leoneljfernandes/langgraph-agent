"""Configuración centralizada del proyecto.

Las variables de entorno se cargan desde .env o el entorno del deploy.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Carga .env de la raíz del repo para todos los entrypoints (serve, ingest, ask, evals).
# No pisa variables que ya estén definidas en el entorno.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logger = logging.getLogger(__name__)


def _output_guard_mode() -> Literal["annotate", "verify"]:
    """Lee OUTPUT_GUARD_MODE; un valor inválido cae a "annotate" con un warning."""
    raw = os.getenv("OUTPUT_GUARD_MODE", "")
    mode = raw.strip().lower() or "annotate"
    if mode in ("annotate", "verify"):
        return mode
    logger.warning("OUTPUT_GUARD_MODE=%r no es válido; se usa 'annotate'", raw)
    return "annotate"


@dataclass
class Settings:
    # ── Supabase ──────────────────────────────────────────────
    supabase_url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", ""))
    supabase_service_key: str = field(
        default_factory=lambda: os.getenv("SUPABASE_SERVICE_KEY", "")
    )

    # ── OpenRouter (API compatible OpenAI) ────────────────────
    openrouter_api_key: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "")
    )
    openrouter_base_url: str = field(
        default_factory=lambda: os.getenv(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        )
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"
        )
    )
    chat_model: str = field(
        default_factory=lambda: os.getenv(
            "OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini"
        )
    )
    # Juez de las evals RAGAS, distinto del generador para no autoevaluarse.
    # `or` y no el default de getenv: la CI puede definir la variable vacía.
    eval_judge_model: str = field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_MODEL")
        or "anthropic/claude-haiku-5.5"
    )

    # ── LangFuse ──────────────────────────────────────────────
    langfuse_public_key: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", "")
    )
    langfuse_secret_key: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", "")
    )
    # LANGFUSE_HOST queda como alias del nombre anterior
    langfuse_base_url: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or "https://cloud.langfuse.com"
    )

    # ── Guardrails ────────────────────────────────────────────
    # "annotate": los tokens salen en vivo y la advertencia se agrega al final.
    # "verify": el stream no manda tokens; la respuesta llega entera, después del output guard.
    output_guard_mode: Literal["annotate", "verify"] = field(
        default_factory=_output_guard_mode
    )

    # ── RAG ───────────────────────────────────────────────────
    chunk_size: int = 800
    chunk_overlap: int = 200
    top_k: int = 5
    similarity_threshold: float = 0.4

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def openai_client_kwargs(self) -> dict:
        return {
            "api_key": self.openrouter_api_key,
            "base_url": self.openrouter_base_url,
        }


settings = Settings()