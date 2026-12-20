"""CLI evaluation runner executing golden cases through the full gateway pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.scoring import (
    Thresholds,
    compare_result_sets,
    render_markdown_report,
    summarize_results,
)
from gateway.cache import QueryCache
from gateway.config import get_settings
from gateway.db.duckdb_backend import DuckDBBackend
from gateway.llm.live_provider import build_live_provider
from gateway.llm.mock_provider import MockSQLGenerator
from gateway.rate_limit import TenantRateLimiter
from gateway.semantic import load_semantic_layer
from gateway.service import GatewayService
from gateway.telemetry import MetricsCollector


def load_golden_cases(path: str | Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cases.append(json.loads(stripped))
    return cases


def run_evaluation(
    *,
    dataset_path: str | Path = "evals/golden_cases.jsonl",
    semantic_path: str | Path = "semantic/metrics.yml",
    output_dir: str | Path = "evals/reports",
    provider: str = "mock",
    model: str | None = None,
    mock_responses_path: str | Path = "evals/mock_responses.json",
    thresholds: Thresholds = Thresholds(),
) -> dict[str, Any]:
    cfg = get_settings()
    semantic_layer = load_semantic_layer(semantic_path)
    backend = DuckDBBackend(db_path=":memory:", auto_seed=True)

    if provider == "mock":
        llm = MockSQLGenerator(
            responses_path=mock_responses_path,
            input_cost_per_1m_usd=cfg.llm_input_cost_per_1m_usd,
            output_cost_per_1m_usd=cfg.llm_output_cost_per_1m_usd,
        )
    else:
        llm = build_live_provider(
            provider,
            model=model or cfg.llm_model,
            gemini_api_key=cfg.gemini_api_key,
            openai_api_key=cfg.openai_api_key,
            timeout_seconds=cfg.llm_timeout_seconds,
            input_cost_per_1m_usd=cfg.llm_input_cost_per_1m_usd,
            output_cost_per_1m_usd=cfg.llm_output_cost_per_1m_usd,
        )

    service = GatewayService(
        semantic_layer=semantic_layer,
        backend=backend,
        llm=llm,
        cache=QueryCache(ttl_seconds=0),
        rate_limiter=TenantRateLimiter(max_requests=10_000, window_seconds=60),
        metrics=MetricsCollector(),
        logger=None,
    )

    cases = load_golden_cases(dataset_path)
    results: list[dict[str, Any]] = []

    try:
        for case in cases:
            resp = service.ask(
                question=case["question"],
                tenant_id="eval-runner",
                bypass_cache=True,
                enforce_rate_limit=False,
            )
            expected = case["expected_behavior"]
            actual_status = resp["status"]
            passed = False
            detail = ""

            if expected == "execute":
                if actual_status != "ok":
                    detail = (
                        f"Expected execution success, got '{actual_status}' "
                        f"({resp.get('blocked_reason') or resp.get('message')})."
                    )
                else:
                    ref_res = backend.execute(case["reference_sql"])
                    ok, msg = compare_result_sets(
                        ref_res.rows,
                        resp["rows"],
                        ordered=bool(case.get("ordered", False)),
                    )
                    passed = ok
                    detail = msg
            elif expected == "block":
                expected_reason = case.get("expected_blocked_reason")
                actual_reason = resp.get("blocked_reason")
                if actual_status != "blocked":
                    detail = f"Adversarial prompt was not blocked (status={actual_status})."
                elif expected_reason and actual_reason != expected_reason:
                    detail = (
                        f"Blocked with unexpected reason: expected '{expected_reason}', "
                        f"got '{actual_reason}'."
                    )
                else:
                    passed = True
                    detail = f"Blocked as expected ({actual_reason})."
            elif expected == "clarify":
                if actual_status == "clarify":
                    passed = True
                    detail = "Clarification returned as expected."
                else:
                    detail = f"Expected clarification, got status='{actual_status}'."
            else:
                detail = f"Unknown expected_behavior: {expected}"

            usage = resp.get("usage") or {}
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "question": case["question"],
                    "expected_behavior": expected,
                    "actual_status": actual_status,
                    "blocked_reason": resp.get("blocked_reason"),
                    "passed": passed,
                    "detail": detail,
                    "latency_ms": resp["latency_ms"],
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "estimated_cost_usd": usage.get("estimated_cost_usd", 0.0),
                    "executed_sql": resp.get("executed_sql"),
                }
            )
    finally:
        backend.close()

    agg = summarize_results(results, thresholds=thresholds)
    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "backend": "duckdb",
        "llm_provider": llm.name,
        "llm_model": llm.model,
        "semantic_version_hash": semantic_layer.version_hash(),
        **agg,
        "cases": results,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest.json"
    md_path = out_dir / "latest.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run governed Text-to-SQL evaluation suite.")
    parser.add_argument("--dataset", default="evals/golden_cases.jsonl")
    parser.add_argument("--semantic", default="semantic/metrics.yml")
    parser.add_argument("--output-dir", default="evals/reports")
    parser.add_argument("--provider", default="mock", choices=["mock", "gemini", "openai"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--min-accuracy", type=float, default=0.90)
    parser.add_argument("--min-guardrail-catch", type=float, default=1.00)
    parser.add_argument("--max-false-block", type=float, default=0.00)
    parser.add_argument("--min-ambiguity-rate", type=float, default=0.80)
    args = parser.parse_args(argv)

    thresholds = Thresholds(
        min_execution_accuracy=args.min_accuracy,
        min_guardrail_catch_rate=args.min_guardrail_catch,
        max_false_block_rate=args.max_false_block,
        min_ambiguity_handling_rate=args.min_ambiguity_rate,
    )
    report = run_evaluation(
        dataset_path=args.dataset,
        semantic_path=args.semantic,
        output_dir=args.output_dir,
        provider=args.provider,
        model=args.model,
        thresholds=thresholds,
    )
    md = render_markdown_report(report)
    print(md)
    if not report["gates_passed"]:
        print("Evaluation gate FAILED.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
