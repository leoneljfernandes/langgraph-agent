"""Dashboards de Grafana (comprobación estática, sin docker ni red).

Cuatro dashboards, uno por fuente: Prometheus, Tempo, Loki y LangFuse (Infinity).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

for _k in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "OPENROUTER_API_KEY"):
    os.environ.setdefault(_k, "dummy")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = ROOT / "infra" / "monitoring" / "grafana" / "dashboards"

FILES = {
    "agent-overview.json": "prometheus",
    "agent-traces.json": "tempo",
    "agent-logs.json": "loki",
    "agent-llm-langfuse.json": "langfuse",
}
DATASOURCE_TYPES = {
    "prometheus": "prometheus",
    "tempo": "tempo",
    "loki": "loki",
    "langfuse": "yesoreyeram-infinity-datasource",
}
DASHBOARDS = [
    json.loads(path.read_text()) for path in sorted(DASHBOARD_DIR.glob("*.json"))
]


def load(name: str) -> dict:
    return json.loads((DASHBOARD_DIR / name).read_text())


def panels(dash: dict) -> list[dict]:
    """Paneles con datos (las filas `row` solo agrupan y no consultan nada)."""
    found = []
    for p in dash["panels"]:
        if p["type"] == "row":
            found.extend(p.get("panels", []))
        else:
            found.append(p)
    return found


def panel(dash: dict, title: str) -> dict:
    [match] = [p for p in panels(dash) if p["title"] == title]
    return match


def exprs(dash: dict, title: str) -> list[str]:
    return [t["expr"] for t in panel(dash, title)["targets"]]


def metric_family_names(exposition: str) -> set[str]:
    """Nombres consultables según `# TYPE`, aunque la serie aún no tenga muestras.

    Las métricas con labels no exponen muestras hasta el primer `.labels()`: solo
    HELP/TYPE. De un histograma se consultan `_bucket`, `_sum` y `_count`.
    """
    names = set()
    for line in exposition.splitlines():
        match = re.match(r"# TYPE (\S+) (\S+)", line)
        if not match:
            continue
        name, kind = match.groups()
        names.add(name)
        if kind == "histogram":
            names |= {f"{name}_bucket", f"{name}_sum", f"{name}_count"}
        elif kind == "counter" and not name.endswith("_total"):
            names.add(f"{name}_total")
    return names


def promql_metric_names(expr: str) -> list[str]:
    # Un nombre de métrica va seguido de su selector `{…}` o de un rango `[…]`
    return re.findall(r"\b([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(?=\{|\[)", expr)


@pytest.fixture
def client_with_traffic():
    from backend.main import app

    client = TestClient(app)  # sin `with`: no corre el lifespan (MCP, tracing)
    client.get("/api/ruta-inexistente")
    metrics.record_llm_usage("synthesize", SimpleNamespace(prompt_tokens=1, completion_tokens=1))
    return client


def test_exactly_the_four_dashboards_exist():
    assert {p.name for p in DASHBOARD_DIR.glob("*.json")} == set(FILES)


def test_common_settings_and_links_between_dashboards():
    for dash in DASHBOARDS:
        assert dash["tags"] == ["langgraph-agent"], dash["uid"]
        assert dash["time"] == {"from": "now-1h", "to": "now"}, dash["uid"]
        assert dash["refresh"] == "30s", dash["uid"]
        assert {"type": "dashboards", "tags": ["langgraph-agent"]}.items() <= next(
            link for link in dash["links"] if link["type"] == "dashboards"
        ).items(), dash["uid"]


def test_dashboard_uids_unique_and_tagged():
    uids = [dash["uid"] for dash in DASHBOARDS]
    assert len(uids) == len(set(uids)) == 4
    assert all(uid.startswith("langgraph-agent-") for uid in uids)


def test_every_panel_uses_a_provisioned_datasource():
    for dash in DASHBOARDS:
        for p in panels(dash):
            ds = p["datasource"]
            assert ds["uid"] in DATASOURCE_TYPES, (dash["uid"], p["title"])
            assert ds["type"] == DATASOURCE_TYPES[ds["uid"]], (dash["uid"], p["title"])
            for target in p.get("targets", []):
                assert target["datasource"] == ds, (dash["uid"], p["title"])


def test_each_dashboard_queries_a_single_source():
    for name, uid in FILES.items():
        dash = load(name)
        assert {p["datasource"]["uid"] for p in panels(dash)} == {uid}, name


def test_panel_ids_unique_within_each_dashboard():
    for dash in DASHBOARDS:
        ids = [p["id"] for p in dash["panels"]] + [
            child["id"] for p in dash["panels"] for child in p.get("panels", [])
        ]
        assert len(ids) == len(set(ids)), dash["uid"]


# ── Prometheus ───────────────────────────────────────────────


def test_prometheus_queries_only_use_exposed_metrics(client_with_traffic):
    exposed = metric_family_names(client_with_traffic.get("/metrics").text)
    overview = load("agent-overview.json")
    for p in panels(overview):
        for target in p["targets"]:
            names = promql_metric_names(target["expr"])
            assert names, (p["title"], target["expr"])
            for name in names:
                assert name in exposed, (p["title"], name)


def test_overview_rows_group_the_panels():
    overview = load("agent-overview.json")
    rows = [p["title"] for p in overview["panels"] if p["type"] == "row"]
    assert rows == ["Tráfico (RED)", "Agente", "LLM", "RAG y herramientas", "Guardrails"]


def test_latency_panel_has_three_quantiles():
    overview = load("agent-overview.json")
    quantiles = [e.split(",")[0] for e in exprs(overview, "Latencia p50/p95/p99 por endpoint")]
    assert quantiles == ["histogram_quantile(0.5", "histogram_quantile(0.95", "histogram_quantile(0.99"]


def test_empty_chunks_ratio_uses_the_decimal_le_label():
    # prometheus-client escribe los buckets con decimales: le="0.0", no le="0"
    overview = load("agent-overview.json")
    [expr] = exprs(overview, "% de búsquedas sin chunks")
    assert 'rag_retrieved_chunks_bucket{le="0.0"}' in expr


def test_counters_show_zero_instead_of_no_data():
    # Sin muestras, una serie con labels no existe: el panel diría "No data"
    overview = load("agent-overview.json")
    for title in (
        "Preguntas/min (chat)",
        "Tokens en el rango",
        "Advertencias de alucinación",
        "Resultados web descartados",
    ):
        [expr] = exprs(overview, title)
        assert expr.endswith(" or vector(0)"), title
    # Sin 5xx el numerador no existe: 0 %, no "No data"
    [expr] = exprs(overview, "Error 5xx %")
    assert 'status=~"5.."}[5m])) or vector(0))' in expr


def test_llm_errors_panel_names_the_nodes_that_count_them():
    overview = load("agent-overview.json")
    titles = [p["title"] for p in panels(overview) if "llm_errors_total" in json.dumps(p)]
    assert titles == ["Errores del LLM en guards y router (fail-open)"]


def test_mean_node_time_survives_when_traffic_stops():
    # rate() de 1 min se vuelve 0/0 = NaN al minuto de la última corrida
    overview = load("agent-overview.json")
    assert exprs(overview, "Tiempo medio por nodo") == [
        "sum by (node) (increase(agent_node_duration_seconds_sum[$__range]))"
        " / sum by (node) (increase(agent_node_duration_seconds_count[$__range]))"
    ]


def test_similarity_is_a_plain_ratio_between_0_and_1():
    defaults = panel(load("agent-overview.json"), "Similitud top-1 (p50)")["fieldConfig"]["defaults"]
    assert (defaults["unit"], defaults["decimals"], defaults["min"], defaults["max"]) == ("none", 2, 0, 1)


# ── Tempo ────────────────────────────────────────────────────


def test_trace_tables_use_traceql_and_link_to_selected_trace():
    traces = load("agent-traces.json")
    variables = {v["name"]: v for v in traces["templating"]["list"]}
    assert variables["trace_id"]["type"] == "textbox"

    tables = [p for p in panels(traces) if p["type"] == "table"]
    assert len(tables) == 4
    for table in tables:
        [target] = table["targets"]
        assert target["queryType"] == "traceql", table["title"]
        [override] = table["fieldConfig"]["overrides"]
        # El frame trae el campo `traceID`, pero Grafana lo muestra como "Trace ID"
        assert override["matcher"] == {"id": "byRegexp", "options": "^(traceID|Trace ID)$"}
        assert "var-trace_id=${__value.raw}" in json.dumps(override), table["title"]

    [viewer] = [p for p in panels(traces) if p["type"] == "traces"]
    # queryType traceId: el backend de Tempo rechaza un trace ID suelto como TraceQL
    assert {k: viewer["targets"][0][k] for k in ("queryType", "query")} == {
        "queryType": "traceId",
        "query": "$trace_id",
    }


def test_slow_nodes_regex_is_valid_traceql():
    # En TraceQL `\.` dentro de un string es un escape inválido: hace falta `\\.`
    traces = load("agent-traces.json")
    [target] = panel(traces, "Nodos lentos (> 3 s)")["targets"]
    assert target["query"] == '{name=~"node\\\\..*" && duration > 3s}'


# ── Loki ─────────────────────────────────────────────────────


def test_logs_dashboard_variables_and_queries():
    logs = load("agent-logs.json")
    variables = {v["name"]: v["type"] for v in logs["templating"]["list"]}
    assert variables == {"trace_id": "textbox", "search": "textbox"}

    for p in panels(logs):
        for target in p["targets"]:
            assert '{job="langgraph-agent"' in target["expr"], p["title"]
    assert exprs(logs, "Logs de una traza") == [
        '{job="langgraph-agent"} | json | trace_id="$trace_id"'
    ]
    [errors] = exprs(logs, "Errores en el rango")
    assert errors.endswith(" or vector(0)")


def test_blocked_runs_get_the_same_route_label_as_prometheus():
    # "agent run finished" lleva route null si el input guard bloqueó; en
    # Prometheus esa corrida es route="none"
    logs = load("agent-logs.json")
    [expr] = exprs(logs, "Corridas por ruta")
    assert '| json | msg="agent run finished" | label_format route=`{{ default "none" .route }}`' in expr


# ── LangFuse (Infinity) ──────────────────────────────────────


def langfuse_queries() -> dict[str, dict]:
    dash = load("agent-llm-langfuse.json")
    queries = {}
    for p in panels(dash):
        for target in p.get("targets", []):
            assert target["type"] == "json", p["title"]
            assert target["source"] == "url", p["title"]
            assert target["url"] == "/api/public/v2/metrics", p["title"]
            assert target["root_selector"] == "data", p["title"]
            [param] = target["url_options"]["params"]
            assert param["key"] == "query", p["title"]
            queries[p["title"]] = json.loads(param["value"])
    return queries


def test_langfuse_queries_are_valid_json_with_the_time_range():
    queries = langfuse_queries()
    assert len(queries) == 6
    for title, query in queries.items():
        assert query["fromTimestamp"] == "${__from:date:iso}", title
        assert query["toTimestamp"] == "${__to:date:iso}", title
        assert query["metrics"], title


def test_langfuse_queries_use_the_v2_observations_view():
    # La API v2 no tiene vista "traces" (responde 400); trazas y sesiones salen
    # de las observaciones
    for title, query in langfuse_queries().items():
        assert query["view"] == "observations", title


def test_high_cardinality_dimension_has_row_limit_and_order():
    # La API exige row_limit y orden desc en una medida para agrupar por sessionId
    [query] = [q for q in langfuse_queries().values() if q["dimensions"] == [{"field": "sessionId"}]]
    assert query["config"]["row_limit"] > 0
    assert query["orderBy"] == [{"field": "sum_totalCost", "direction": "desc"}]


def test_langfuse_dashboard_links_to_langfuse_cloud():
    dash = load("agent-llm-langfuse.json")
    [text] = [p for p in panels(dash) if p["type"] == "text"]
    assert "https://us.cloud.langfuse.com" in text["options"]["content"]


def test_daily_langfuse_panels_look_at_the_last_7_days():
    # Con el rango por defecto (1 h) una agregación por día queda vacía o en una barra
    dash = load("agent-llm-langfuse.json")
    for title in ("Costo por día y modelo", "Tokens por día"):
        p = panel(dash, title)
        assert p["timeFrom"] == "7d", title
        assert "7 días" in p["description"], title
