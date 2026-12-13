"""El runner de evals debe poder fallar la CI (antes siempre terminaba con exit 0)."""

from tests.eval_runner import check_thresholds

OK = {"passed": True}
BAD = {"passed": False}


def check(g=(), r=(), rag=(), mg=90, mr=75, mf=0.7, web=()):
    return check_thresholds(list(g), list(r), list(rag), mg, mr, mf, web_results=list(web))


def test_all_good():
    assert check(g=[OK] * 10, r=[OK] * 4) == []


def test_guardrail_regression_fails():
    assert "guardrails" in check(g=[OK] * 5 + [BAD] * 5)[0]


def test_router_threshold():
    assert check(r=[OK, BAD, BAD, BAD])[0].startswith("router")


def test_skipped_router_queries_do_not_count():
    assert check(r=[{"skipped": True, "passed": True}]) == []


def test_not_executed_batteries_are_ignored():
    assert check() == []  # p. ej. --rag-only no evalúa guardrails


def test_rag_low_faithfulness():
    rag = [{"faithfulness": 0.2, "context_precision": 1, "context_recall": 1, "answer_relevancy": 1}]
    assert "rag" in check(rag=rag)[0]


def test_rag_all_errors_is_a_failure():
    assert "rag" in check(rag=[{"error": "boom"}])[0]


def test_rag_summary_has_the_keys_the_report_prints_even_if_all_queries_errored():
    """Regresión: con todos los resultados en error, el reporte fallaba con KeyError."""
    from tests.eval_runner import compute_rag_summary

    summary = compute_rag_summary([{"error": "boom"}])
    for key in ("avg_faithfulness", "avg_context_precision", "avg_context_recall", "avg_answer_relevancy"):
        assert key in summary


def test_web_low_faithfulness_fails():
    assert "web" in check(web=[{"faithfulness": 0.2, "answer_relevancy": 1, "cites_web": True}])[0]


def test_web_citation_rate_fails():
    assert "web" in check(web=[{"faithfulness": 1, "answer_relevancy": 1, "cites_web": False}] * 5)[0]


def test_web_good_passes():
    assert check(web=[{"faithfulness": 0.9, "answer_relevancy": 0.9, "cites_web": True}] * 5) == []


def test_web_all_errors_is_a_failure():
    assert "web" in check(web=[{"error": "boom"}])[0]
