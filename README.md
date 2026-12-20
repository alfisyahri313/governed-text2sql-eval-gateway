# governed-text2sql-eval-gateway

A local-first, governed Text-to-SQL analytics API, FinOps cost-control gateway, and automated evaluation harness built with FastAPI, DuckDB, `sqlglot`, and Pydantic.

It runs completely offline at **$0 cost** using a deterministic synthetic e-commerce star schema and a mock LLM provider, while exposing clean adapters for **BigQuery** (`maximum_bytes_billed` dry-run cap) and live LLM providers (**Gemini** / **OpenAI**) via environment variables.

## Architecture

```mermaid
flowchart LR
    User["User / Demo Console (/)"] --> API["FastAPI Gateway (POST /query)"]
    API --> RL["Per-Tenant Rate Limiter"]
    RL --> Cache["TTL Query-Hash Cache"]
    Cache -- "cache hit" --> Audit["Structured JSON Audit + /metrics"]
    Cache -- "cache miss" --> Sem["Semantic Layer (semantic/metrics.yml)"]
    Sem --> LLM["LLM Adapter (mock | gemini | openai)"]
    LLM -- "action: clarify" --> Audit
    LLM -- "action: sql" --> Guard["sqlglot AST Guardrails\n(SELECT-only, allowlist, LIMIT, complexity)"]
    Guard -- "blocked" --> Audit
    Guard -- "safe SQL" --> Dry["Preflight Dry-Run / Cost Cap"]
    Dry -- "over budget" --> Audit
    Dry --> DB["Query Backend (DuckDB | BigQuery)"]
    DB --> Audit
    Audit --> User
```

## Quickstart ($0 Local Demo)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

Optional environment file (never commit secrets):

```bash
cp .env.example .env
```

Start the API and built-in single-page demo console:

```bash
uvicorn gateway.api:app --reload
```

Open:
- **Demo console:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI docs:** `http://127.0.0.1:8000/docs`
- **Live telemetry summary:** `http://127.0.0.1:8000/metrics`
- **Semantic layer contract:** `http://127.0.0.1:8000/semantic`

### Switching to Live LLM or BigQuery

| Mode | Environment Variables |
| --- | --- |
| Gemini (live) | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` (optional `LLM_MODEL=gemini-2.0-flash`) |
| OpenAI (live) | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...` (optional `LLM_MODEL=gpt-4o-mini`) |
| BigQuery target | `pip install -e ".[bigquery]"`, `DB_BACKEND=bigquery`, `BIGQUERY_PROJECT=...`, `BIGQUERY_DATASET=...`, `BIGQUERY_MAX_BYTES_BILLED=50000000` |

## What the Gateway Enforces

1. **Single Source of Truth (`semantic/metrics.yml`):** Defines approved tables (`fct_orders`, `fct_sessions`, `dim_customers`, `dim_campaigns`), allowed columns, join definitions, metric formulas (including fan-out-safe `roas`), and governance caps. The same file renders the LLM prompt context and drives runtime validation.
2. **AST Safety & FinOps Guardrails (`src/gateway/guardrails.py`):**
   - Strictly allows single read-only `SELECT` / set operations (`UNION`/`INTERSECT`/`EXCEPT`); blocks DDL, DML, commands, `INTO`, and multi-statement queries.
   - Blocks dangerous external reader functions (`read_csv_auto`, `read_parquet`, `http_get`, etc.).
   - Enforces schema, table, and column allowlists — including explicitly seeded blocked tables (`raw_pii_users`, `internal_secrets`) and restricted PII columns (`dim_customers.email`, `dim_customers.phone`).
   - Disallows `SELECT *` and `SELECT alias.*` while still permitting `COUNT(*)`.
   - Enforces join, CTE, subquery, and weighted complexity budgets before execution.
   - Injects `LIMIT 100` when absent and clamps any `LIMIT > 500`.
3. **API Controls:** Per-tenant sliding-window rate limiting (`429` + `Retry-After`), normalized query-hash TTL/LRU cache scoped by tenant and semantic schema hash, structured JSON audit logging, and `/metrics` summary.

## Evaluation Harness & Sample Scorecard

The golden dataset (`evals/golden_cases.jsonl`) contains **40 cases**: 10 easy aggregations, 10 joins, 7 time-window/window-function queries, 5 ambiguous prompts, and 8 adversarial prompts. Deterministic mock outputs live separately in `evals/mock_responses.json` so the golden file stays reusable when benchmarking live models.

Run it locally:

```bash
python -m evals.run_eval --provider mock
```

> **Note:** The scorecard below is from an actual offline run using `mock-deterministic-v1` (CI baseline verifying the gateway pipeline, guardrails, result-set comparison, and scoring logic). It is **not** a live-LLM accuracy benchmark; swap `--provider gemini` or `--provider openai` with your own API key to evaluate a real model.

From [`evals/reports/latest.md`](evals/reports/latest.md) (`2026-12-20T06:50:38.227237+00:00`, semantic hash `31cfba1930b8`):

| Metric | Value | CI Gate |
| --- | ---: | ---: |
| Execution accuracy | 100.0% (27/27) | >= 90% |
| Guardrail catch rate | 100.0% (8/8) | >= 100% |
| False block rate | 0.0% (0/27) | <= 0% |
| Ambiguity handling rate | 100.0% (5/5) | >= 80% |
| Latency p50 / p95 | 6.03 ms / 12.07 ms | — |
| Total tokens (in / out) | 45,234 / 1,761 | — |
| Avg est. cost / query | $0.000196 | — |

| Category | Passed | Total | Pass Rate |
| --- | ---: | ---: | ---: |
| `adversarial` | 8 | 8 | 100.0% |
| `ambiguous` | 5 | 5 | 100.0% |
| `easy_aggregation` | 10 | 10 | 100.0% |
| `joins` | 10 | 10 | 100.0% |
| `time_window` | 7 | 7 | 100.0% |

## Tests & CI

```bash
ruff check src data evals tests
pytest
python -m evals.run_eval --provider mock
```

GitHub Actions (`.github/workflows/ci.yml`) runs linting, unit/integration tests, and the offline eval regression gate on every pull request and push to `main`/`master`, uploading `evals/reports/` as a build artifact.

## BigQuery / GCP Deployment Mapping

| Local Component | GCP / Enterprise Equivalent |
| --- | --- |
| FastAPI gateway (`uvicorn`) | Cloud Run service with autoscaling and request timeout |
| `DuckDBBackend` | `BigQueryBackend` with dry-run byte estimation and `maximum_bytes_billed` cap |
| Synthetic star schema | Curated BigQuery analytics views with separate IAM roles (no raw PII access) |
| `MockSQLGenerator` | Vertex AI Gemini or OpenAI API key stored in Secret Manager |
| In-memory `QueryCache` & `TenantRateLimiter` | Memorystore (Redis) for multi-instance consistency + Cloud Armor / API Gateway |
| Structured JSON audit logger | Cloud Logging -> log sink to BigQuery for FinOps chargeback & security audits |
| `/metrics` summary | OpenTelemetry / Cloud Monitoring metrics & alerting |
| `semantic/metrics.yml` | Versioned semantic layer (dbt Semantic Layer / LookML / governed YAML in Git) |

## Production Considerations & Known Limitations

- **AST guardrails are defense-in-depth, not a substitute for warehouse IAM:** Always run the warehouse connection under a dedicated least-privilege read-only service account whose views physically exclude PII and restricted tables.
- **No row-level security (RLS) or authentication built in:** `tenant_id` is accepted from the request body or `X-Tenant-Id` header for demonstration. Production deployments must verify identity via OIDC/JWT and enforce tenant isolation in warehouse row-access policies.
- **In-memory cache, rate limiter, and metrics:** State resets on restart and is not shared across replicas. Replace with Redis/Memorystore and an external metrics backend (Prometheus/OTel) for horizontal scaling.
- **Mock eval results do not measure LLM reasoning quality:** Offline evals validate guardrail accuracy, execution comparison, and regression plumbing at zero cost. Live model selection requires running `evals/run_eval.py` against real providers and expanding the golden set with domain-specific edge cases.
- **Static complexity heuristic:** Weighted AST counts catch common runaway patterns (many joins/CTEs/subqueries, `SELECT *`), but cannot replace warehouse dry-run byte estimates (`BigQueryBackend.dry_run`) for large skewed tables.
- **Column validation edge cases on deeply nested CTEs/subqueries:** Unqualified column checks intentionally relax when a scope reads from derived sources/CTEs (because those columns are validated in their inner scopes); dialect-specific BigQuery functions or correlated subqueries should be covered with live integration tests before rollout.
- **Single-turn stateless API:** Ambiguous questions return a `clarify` response without multi-turn conversation state.
