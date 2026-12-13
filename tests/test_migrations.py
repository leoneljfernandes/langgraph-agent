"""Permisos de la migración de ingesta (comprobación estática, sin base de datos)."""

from __future__ import annotations

import re
from pathlib import Path

MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "supabase/migrations/20261213000001_idempotent_ingest_hnsw.sql"
)


def sql() -> str:
    # Sin comentarios y con los espacios colapsados
    return " ".join(re.sub(r"--[^\n]*", "", MIGRATION.read_text()).split()).lower()


def test_functions_are_only_executable_by_service_role():
    text = sql()
    assert (
        "revoke execute on function replace_document(text, text, text, jsonb, text, jsonb), "
        "match_embeddings(vector, float, int) from public, anon, authenticated;"
    ) in text
    for signature in ("replace_document(text, text, text, jsonb, text, jsonb)",
                      "match_embeddings(vector, float, int)"):
        assert f"grant execute on function {signature} to service_role;" in text


def test_tables_have_row_level_security():
    text = sql()
    for table in ("documents", "embeddings", "conversations", "evals"):
        assert f"alter table {table} enable row level security;" in text
