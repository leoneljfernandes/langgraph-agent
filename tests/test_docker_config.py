"""Configuración Docker del servidor MCP (comprobación estática, sin docker)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def lines(name: str) -> list[str]:
    return [line.strip() for line in (ROOT / name).read_text().splitlines()]


def test_mcp_image_has_no_secrets_no_runtime_sync_and_local_port():
    ignored = lines(".dockerignore")
    for pattern in ("**/.env", "**/.env.*", "!**/.env.template", "**/.venv"):
        assert pattern in ignored
    assert any(l.startswith("CMD ") and "uv run --no-sync " in l for l in lines("Dockerfile.mcp"))
    assert '- "127.0.0.1:8100:8000"' in lines("docker-compose.yml")
