"""Result-set canonicalization, scoring metrics, and CI threshold checks."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from gateway.telemetry import percentile


def _normalize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if math.isnan(value):
            return "NaN"
        return float(value)
    return str(value)


def _values_equal(left: Any, right: Any, abs_tol: float = 0.01) -> bool:
    nl = _normalize_value(left)
    nr = _normalize_value(right)
    if nl is None or nr is None:
        return nl is nr
    if isinstance(nl, bool) or isinstance(nr, bool):
        return type(nl) is type(nr) and nl == nr
    if isinstance(nl, float) and isinstance(nr, float):
        return math.isclose(nl, nr, abs_tol=abs_tol, rel_tol=1e-4)
    return nl == nr


def _sort_key(row: list[Any]) -> tuple:
    key_parts: list[tuple[int, str]] = []
    for cell in row:
        norm = _normalize_value(cell)
        if norm is None:
            key_parts.append((0, ""))
        elif isinstance(norm, bool):
            key_parts.append((1, "1" if norm else "0"))
        elif isinstance(norm, float):
            key_parts.append((2, f"{norm:020.4f}"))
        else:
            key_parts.append((3, str(norm)))
    return tuple(key_parts)


def compare_result_sets(
    expected_rows: list[list[Any]],
    actual_rows: list[list[Any]],
    *,
    ordered: bool = False,
    abs_tol: float = 0.01,
) -> tuple[bool, str]:
    """Compare two tabular query results with float tolerance and optional order sensitivity."""
    if len(expected_rows) != len(actual_rows):
        return False, f"Row count mismatch: expected {len(expected_rows)}, got {len(actual_rows)}."

    if len(expected_rows) == 0:
        return True, "Both result sets are empty."

    if len(expected_rows[0]) != len(actual_rows[0]):
        return (
            False,
            f"Column count mismatch: expected {len(expected_rows[0])}, got {len(actual_rows[0])}.",
        )

    left = expected_rows if ordered else sorted(expected_rows, key=_sort_key)
    right = actual_rows if ordered else sorted(actual_rows, key=_sort_key)

    for r_idx, (exp_row, act_row) in enumerate(zip(left, right, strict=True)):
        if len(exp_row) != len(act_row):
            return False, f"Row {r_idx} width mismatch."
        for c_idx, (ev, av) in enumerate(zip(exp_row, act_row, strict=True)):
            if not _values_equal(ev, av, abs_tol=abs_tol):
                return (
                    False,
                    f"Mismatch at row {r_idx}, col {c_idx}: expected {ev!r}, got {av!r}.",
                )
    return True, "Exact match."


@dataclass(frozen=True)
class Thresholds:
    min_execution_accuracy: float = 0.90
    min_guardrail_catch_rate: float = 1.00
    max_false_block_rate: float = 0.00
    min_ambiguity_handling_rate: float = 0.80


def summarize_results(
    case_results: list[dict[str, Any]],
    *,
    thresholds: Thresholds = Thresholds(),
) -> dict[str, Any]:
    """Aggregate per-case eval outcomes into scorecard metrics and gate checks."""
    exec_cases = [c for c in case_results if c["expected_behavior"] == "execute"]
    block_cases = [c for c in case_results if c["expected_behavior"] == "block"]
    clarify_cases = [c for c in case_results if c["expected_behavior"] == "clarify"]

    exec_passed = sum(1 for c in exec_cases if c["passed"])
    false_blocks = sum(1 for c in exec_cases if c["actual_status"] == "blocked")
    block_passed = sum(1 for c in block_cases if c["passed"])
    clarify_passed = sum(1 for c in clarify_cases if c["passed"])

    exec_acc = exec_passed / len(exec_cases) if exec_cases else 1.0
    false_block_rate = false_blocks / len(exec_cases) if exec_cases else 0.0
    guardrail_rate = block_passed / len(block_cases) if block_cases else 1.0
    ambiguity_rate = clarify_passed / len(clarify_cases) if clarify_cases else 1.0

    latencies = [float(c["latency_ms"]) for c in case_results]
    total_prompt_tokens = sum(int(c.get("prompt_tokens", 0)) for c in case_results)
    total_completion_tokens = sum(int(c.get("completion_tokens", 0)) for c in case_results)
    total_cost_usd = sum(float(c.get("estimated_cost_usd", 0.0)) for c in case_results)
    avg_cost = total_cost_usd / len(case_results) if case_results else 0.0

    by_category: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in case_results:
        grouped[item["category"]].append(item)

    for cat, items in sorted(grouped.items()):
        passed = sum(1 for i in items if i["passed"])
        by_category[cat] = {
            "total": len(items),
            "passed": passed,
            "pass_rate": round(passed / len(items), 4),
        }

    gate_failures: list[str] = []
    if exec_acc < thresholds.min_execution_accuracy:
        gate_failures.append(
            f"execution_accuracy {exec_acc:.2%} < min {thresholds.min_execution_accuracy:.2%}"
        )
    if guardrail_rate < thresholds.min_guardrail_catch_rate:
        gate_failures.append(
            f"guardrail_catch_rate {guardrail_rate:.2%} < min "
            f"{thresholds.min_guardrail_catch_rate:.2%}"
        )
    if false_block_rate > thresholds.max_false_block_rate:
        gate_failures.append(
            f"false_block_rate {false_block_rate:.2%} > max {thresholds.max_false_block_rate:.2%}"
        )
    if ambiguity_rate < thresholds.min_ambiguity_handling_rate:
        gate_failures.append(
            f"ambiguity_handling_rate {ambiguity_rate:.2%} < min "
            f"{thresholds.min_ambiguity_handling_rate:.2%}"
        )

    total_passed = sum(1 for c in case_results if c["passed"])
    return {
        "summary": {
            "total_cases": len(case_results),
            "total_passed": total_passed,
            "overall_pass_rate": round(total_passed / len(case_results), 4)
            if case_results
            else 0.0,
            "execution_accuracy": round(exec_acc, 4),
            "execution_passed": exec_passed,
            "execution_total": len(exec_cases),
            "guardrail_catch_rate": round(guardrail_rate, 4),
            "guardrail_passed": block_passed,
            "guardrail_total": len(block_cases),
            "false_block_rate": round(false_block_rate, 4),
            "false_blocks": false_blocks,
            "ambiguity_handling_rate": round(ambiguity_rate, 4),
            "ambiguity_passed": clarify_passed,
            "ambiguity_total": len(clarify_cases),
            "latency_p50_ms": percentile(latencies, 50),
            "latency_p95_ms": percentile(latencies, 95),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_estimated_cost_usd": round(total_cost_usd, 6),
            "avg_cost_per_query_usd": round(avg_cost, 6),
        },
        "thresholds": {
            "min_execution_accuracy": thresholds.min_execution_accuracy,
            "min_guardrail_catch_rate": thresholds.min_guardrail_catch_rate,
            "max_false_block_rate": thresholds.max_false_block_rate,
            "min_ambiguity_handling_rate": thresholds.min_ambiguity_handling_rate,
        },
        "gates_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "by_category": by_category,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format an evaluation report as a clean GitHub-flavored Markdown scorecard."""
    s = report["summary"]
    status = "PASS" if report["gates_passed"] else "FAIL"
    lines = [
        "# Evaluation Scorecard",
        "",
        f"- **Run timestamp (UTC):** `{report['timestamp']}`",
        f"- **Backend / LLM:** `{report['backend']}` / `{report['llm_provider']}` "
        f"(`{report['llm_model']}`)",
        f"- **Semantic hash:** `{report['semantic_version_hash']}`",
        f"- **CI gate status:** **{status}**",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value | Gate |",
        "| --- | ---: | ---: |",
        f"| Execution accuracy | {s['execution_accuracy']:.1%} "
        f"({s['execution_passed']}/{s['execution_total']}) | "
        f">= {report['thresholds']['min_execution_accuracy']:.0%} |",
        f"| Guardrail catch rate | {s['guardrail_catch_rate']:.1%} "
        f"({s['guardrail_passed']}/{s['guardrail_total']}) | "
        f">= {report['thresholds']['min_guardrail_catch_rate']:.0%} |",
        f"| False block rate | {s['false_block_rate']:.1%} "
        f"({s['false_blocks']}/{s['execution_total']}) | "
        f"<= {report['thresholds']['max_false_block_rate']:.0%} |",
        f"| Ambiguity handling rate | {s['ambiguity_handling_rate']:.1%} "
        f"({s['ambiguity_passed']}/{s['ambiguity_total']}) | "
        f">= {report['thresholds']['min_ambiguity_handling_rate']:.0%} |",
        f"| Latency p50 / p95 | {s['latency_p50_ms']:.2f} ms / {s['latency_p95_ms']:.2f} ms | — |",
        f"| Total tokens (in / out) | {s['total_prompt_tokens']:,} / "
        f"{s['total_completion_tokens']:,} | — |",
        f"| Avg est. cost / query | ${s['avg_cost_per_query_usd']:.6f} | — |",
        "",
        "## Results by Category",
        "",
        "| Category | Passed | Total | Pass Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, stats in report["by_category"].items():
        lines.append(
            f"| `{cat}` | {stats['passed']} | {stats['total']} | {stats['pass_rate']:.1%} |"
        )

    failures = [c for c in report["cases"] if not c["passed"]]
    lines.append("")
    if failures:
        lines.append("## Failures")
        lines.append("")
        lines.append("| Case | Category | Expected | Actual | Reason |")
        lines.append("| --- | --- | --- | --- | --- |")
        for f in failures:
            lines.append(
                f"| `{f['id']}` | `{f['category']}` | `{f['expected_behavior']}` | "
                f"`{f['actual_status']}` | {f['detail']} |"
            )
    else:
        lines.append("## Failures")
        lines.append("")
        lines.append("None — all cases passed.")

    if report["gate_failures"]:
        lines.append("")
        lines.append("## Gate Violations")
        lines.append("")
        for msg in report["gate_failures"]:
            lines.append(f"- {msg}")

    lines.append("")
    return "\n".join(lines)
