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


def rag_result(**overrides):
    return {
        "faithfulness": 1, "context_precision": 1, "context_recall": 1, "answer_relevancy": 1,
    } | overrides


def test_hit_rate_threshold():
    rag = [rag_result(retrieval_hit=True), rag_result(retrieval_hit=False)]
    assert check(rag=rag) == ["rag: hit_rate 0.5 < 0.8"]
    assert check_thresholds([], [], rag, 90, 75, 0.7, min_hit_rate=0.5) == []


def test_rag_summary_has_hit_rate_n_and_std():
    from tests.eval_runner import compute_rag_summary

    summary = compute_rag_summary([
        rag_result(faithfulness=1.0, retrieval_hit=True),
        rag_result(faithfulness=0.5, retrieval_hit=True),
        {"error": "boom"},
    ])
    assert (summary["total"], summary["n"]) == (3, 2)
    assert summary["hit_rate"] == 1.0
    assert summary["std_faithfulness"] == 0.25


def test_report_prints_n_next_to_each_average(capsys):
    from tests.eval_runner import print_rag_summary
    from tests.rag_eval import print_summary

    results = [rag_result(retrieval_hit=True)]
    print_rag_summary(results)
    lines = [l for l in capsys.readouterr().out.splitlines() if ":" in l and "(faith" not in l]
    assert len(lines) == 5 and all("n=1" in l for l in lines)

    print_summary(results, 1.0)
    assert capsys.readouterr().out.count("n=1") == 5


def test_report_survives_all_queries_errored(capsys):
    from tests.rag_eval import print_summary

    print_summary([{"id": "x", "question": "q", "error": "boom"}], 1.0)
    assert "n=0" in capsys.readouterr().out
