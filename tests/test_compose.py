"""Stack de monitoreo (comprobación estática, sin docker)."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def services() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.monitoring.yml").read_text())["services"]


def test_compose_has_no_local_langfuse_nor_latest_tags():
    svc = services()
    assert "langfuse" not in svc and "langfuse-db" not in svc
    # Cada imagen lleva un tag explícito: sin tag, Docker asume "latest"
    for s in svc.values():
        assert ":" in s["image"] and not s["image"].endswith(":latest"), s["image"]


def test_grafana_password_comes_from_env():
    env = services()["grafana"]["environment"]
    # ":?" hace fallar a compose si la variable falta o está vacía
    assert env["GF_SECURITY_ADMIN_PASSWORD"].startswith("${GRAFANA_ADMIN_PASSWORD:?")
    assert env["GF_SECURITY_ADMIN_USER"] == "${GRAFANA_ADMIN_USER:-admin}"
    assert "GRAFANA_ADMIN_PASSWORD=" in (ROOT / ".env.template").read_text().splitlines()


def test_monitoring_ports_are_only_published_on_loopback():
    for name, service in services().items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name}: {port}"
