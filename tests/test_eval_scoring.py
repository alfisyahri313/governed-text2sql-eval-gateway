"""Unit tests for eval result comparison, summary aggregation, and threshold gates."""

from __future__ import annotations

from evals.scoring import Thresholds, compare_result_sets, summarize_results
from gateway.telemetry import percentile


def test_compare_result_sets_handles_ordering_and_float_tolerance() -> None:
    ok, _ = compare_result_sets(
        [["EU", 100.004], ["NA", 200.0]],
        [["NA", 200.003], ["EU", 100.0]],
        ordered=False,
        abs_tol=0.01,
    )
    assert ok is True

    ordered_ok, msg = compare_result_sets(
        [["EU", 100.0], ["NA", 200.0]],
        [["NA", 200.0], ["EU", 100.0]],
        ordered=True,
    )
    assert ordered_ok is False
    assert "Mismatch" in msg


def test_compare_result_sets_detects_shape_and_null_differences() -> None:
    row_mismatch, _ = compare_result_sets([[1]], [[1], [2]])
    assert row_mismatch is False

    col_mismatch, _ = compare_result_sets([[1, 2]], [[1]])
    assert col_mismatch is False

    null_ok, _ = compare_result_sets([[None, True]], [[None, True]])
    assert null_ok is True

    bool_vs_int, _ = compare_result_sets([[True]], [[1]])
    assert bool_vs_int is False


def test_summarize_results_and_gate_failures() -> None:
    cases = [
        {
            "id": "e1",
            "category": "easy",
            "expected_behavior": "execute",
            "actual_status": "ok",
            "passed": True,
            "latency_ms": 10.0,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "estimated_cost_usd": 0.00003,
        },
        {
            "id": "e2",
            "category": "easy",
            "expected_behavior": "execute",
            "actual_status": "blocked",
            "passed": False,
            "latency_ms": 12.0,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "estimated_cost_usd": 0.00003,
        },
        {
            "id": "a1",
            "category": "adv",
            "expected_behavior": "block",
            "actual_status": "blocked",
            "passed": True,
            "latency_ms": 4.0,
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "estimated_cost_usd": 0.00002,
        },
    ]
    report = summarize_results(cases, thresholds=Thresholds())
    assert report["gates_passed"] is False
    assert report["summary"]["execution_accuracy"] == 0.5
    assert report["summary"]["false_block_rate"] == 0.5
    assert report["summary"]["guardrail_catch_rate"] == 1.0
    assert len(report["gate_failures"]) == 2


def test_percentile_calculation() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([5.0], 50) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0
