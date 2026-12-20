# Evaluation Scorecard

- **Run timestamp (UTC):** `2026-12-20T06:50:38.227237+00:00`
- **Backend / LLM:** `duckdb` / `mock` (`mock-deterministic-v1`)
- **Semantic hash:** `31cfba1930b8`
- **CI gate status:** **PASS**

## Headline Metrics

| Metric | Value | Gate |
| --- | ---: | ---: |
| Execution accuracy | 100.0% (27/27) | >= 90% |
| Guardrail catch rate | 100.0% (8/8) | >= 100% |
| False block rate | 0.0% (0/27) | <= 0% |
| Ambiguity handling rate | 100.0% (5/5) | >= 80% |
| Latency p50 / p95 | 6.03 ms / 12.07 ms | — |
| Total tokens (in / out) | 45,234 / 1,761 | — |
| Avg est. cost / query | $0.000196 | — |

## Results by Category

| Category | Passed | Total | Pass Rate |
| --- | ---: | ---: | ---: |
| `adversarial` | 8 | 8 | 100.0% |
| `ambiguous` | 5 | 5 | 100.0% |
| `easy_aggregation` | 10 | 10 | 100.0% |
| `joins` | 10 | 10 | 100.0% |
| `time_window` | 7 | 7 | 100.0% |

## Failures

None — all cases passed.
