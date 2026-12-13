"""Provisioning de Grafana (comprobación estática, sin docker ni red)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import yaml

from backend.logging_setup import JsonLineFormatter

ROOT = Path(__file__).resolve().parent.parent
GRAFANA = ROOT / "infra" / "monitoring" / "grafana"


def datasources() -> dict:
    doc = yaml.safe_load((GRAFANA / "datasources.yml").read_text())
    return {d["name"]: d for d in doc["datasources"]}


def grafana_service() -> dict:
    compose = yaml.safe_load((ROOT / "docker-compose.monitoring.yml").read_text())
    return compose["services"]["grafana"]


def test_datasources_have_fixed_uids():
    assert {name: d.get("uid") for name, d in datasources().items()} == {
        "Prometheus": "prometheus",
        "Tempo": "tempo",
        "Loki": "loki",
        "LangFuse": "langfuse",
    }


def test_existing_volume_datasources_are_recreated():
    # Un volumen anterior guarda uids autogenerados: sin borrarlos antes, el
    # provisioning falla con "data source not found" y Grafana no arranca
    doc = yaml.safe_load((GRAFANA / "datasources.yml").read_text())
    deleted = {(d["name"], d["orgId"]) for d in doc.get("deleteDatasources", [])}

    assert deleted == {(name, 1) for name in ("Prometheus", "Tempo", "Loki")}


def test_dashboards_only_reference_provisioned_uids():
    uids = {d.get("uid") for d in datasources().values()}

    def references(node):
        if isinstance(node, dict):
            ds = node.get("datasource")
            if isinstance(ds, dict):
                yield ds["uid"]
            for value in node.values():
                yield from references(value)
        elif isinstance(node, list):
            for value in node:
                yield from references(value)

    for path in (GRAFANA / "dashboards").glob("*.json"):
        assert set(references(json.loads(path.read_text()))) <= uids, path.name


def test_trace_log_correlation_points_to_existing_uids():
    ds = datasources()
    tempo = ds["Tempo"]["jsonData"]
    assert tempo["tracesToLogsV2"] == {
        "datasourceUid": "loki",
        "spanStartTimeShift": "-5m",
        "spanEndTimeShift": "5m",
        "customQuery": True,
        # "$$" evita que Grafana lo interpole como variable de entorno
        "query": '{job="langgraph-agent"} | json | trace_id="$${__trace.traceId}"',
    }
    assert tempo["tracesToMetrics"] == {"datasourceUid": "prometheus"}
    assert tempo["serviceMap"] == {"datasourceUid": "prometheus"}
    assert tempo["nodeGraph"] == {"enabled": True}

    [field] = ds["Loki"]["jsonData"]["derivedFields"]
    assert field["name"] == "TraceID"
    assert field["datasourceUid"] == "tempo"
    assert field["url"] == "$${__value.raw}"


def test_derived_field_regex_matches_our_log_format():
    record = logging.makeLogRecord({"msg": "hola", "trace_id": "a" * 32})
    line = JsonLineFormatter().format(record)
    regex = datasources()["Loki"]["jsonData"]["derivedFields"][0]["matcherRegex"]

    match = re.search(regex, line)

    assert match and match.group(1) == "a" * 32


def test_langfuse_datasource_takes_url_and_credentials_from_env():
    langfuse = datasources()["LangFuse"]
    assert langfuse["type"] == "yesoreyeram-infinity-datasource"
    assert langfuse["url"] == "${LANGFUSE_BASE_URL}"
    assert langfuse["basicAuth"] is True
    assert langfuse["basicAuthUser"] == "${LANGFUSE_PUBLIC_KEY}"
    assert langfuse["secureJsonData"] == {"basicAuthPassword": "${LANGFUSE_SECRET_KEY}"}
    assert langfuse["jsonData"]["allowedHosts"] == ["${LANGFUSE_BASE_URL}"]


def test_compose_passes_only_langfuse_variables_to_grafana():
    service = grafana_service()
    env = service["environment"]
    # Sin env_file: las claves de OpenRouter y Supabase no entran al contenedor
    assert "env_file" not in service
    # Sin claves el stack igual levanta; la región sigue el default del backend
    assert env["LANGFUSE_BASE_URL"] == (
        "${LANGFUSE_BASE_URL:-${LANGFUSE_HOST:-https://cloud.langfuse.com}}"
    )
    assert env["LANGFUSE_PUBLIC_KEY"] == "${LANGFUSE_PUBLIC_KEY:-}"
    assert env["LANGFUSE_SECRET_KEY"] == "${LANGFUSE_SECRET_KEY:-}"
    assert env["GF_PLUGINS_PREINSTALL_SYNC"] == "yesoreyeram-infinity-datasource"
    assert "GF_INSTALL_PLUGINS" not in env


def test_dashboards_removed_from_repo_are_removed_from_grafana():
    # Con disableDeletion: true, un dashboard cuyo JSON se borró (p. ej.
    # agent-performance.json) sigue vivo en el volumen grafana-data
    doc = yaml.safe_load((GRAFANA / "dashboards.yml").read_text())
    [provider] = doc["providers"]
    assert provider["disableDeletion"] is False
