"""FastAPI application exposing the governed Text-to-SQL gateway and demo console."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from gateway.cache import QueryCache
from gateway.config import Settings, get_settings
from gateway.db.base import QueryBackend
from gateway.db.bigquery_backend import BigQueryBackend
from gateway.db.duckdb_backend import DuckDBBackend
from gateway.llm.base import SQLGenerator
from gateway.llm.live_provider import build_live_provider
from gateway.llm.mock_provider import MockSQLGenerator
from gateway.rate_limit import TenantRateLimiter
from gateway.semantic import load_semantic_layer
from gateway.service import GatewayService, RateLimitExceededError
from gateway.telemetry import MetricsCollector, configure_audit_logger

STATIC_DIR = Path(__file__).parent / "static"
EVAL_REPORT_PATH = Path("evals/reports/latest.json")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, description="Analytics question.")
    tenant_id: str | None = Field(
        default=None,
        description="Tenant identifier for rate limiting and cache isolation.",
    )
    bypass_cache: bool = Field(
        default=False,
        description="When true, forces fresh generation and execution.",
    )


def _build_backend(settings: Settings) -> QueryBackend:
    if settings.db_backend == "bigquery":
        return BigQueryBackend(
            project=settings.bigquery_project,
            dataset=settings.bigquery_dataset,
            location=settings.bigquery_location,
            max_bytes_billed=settings.bigquery_max_bytes_billed,
        )
    return DuckDBBackend(db_path=settings.duckdb_path, auto_seed=True)


def _build_llm(settings: Settings) -> SQLGenerator:
    if settings.llm_provider == "mock":
        return MockSQLGenerator(
            input_cost_per_1m_usd=settings.llm_input_cost_per_1m_usd,
            output_cost_per_1m_usd=settings.llm_output_cost_per_1m_usd,
        )
    return build_live_provider(
        settings.llm_provider,
        model=settings.llm_model,
        gemini_api_key=settings.gemini_api_key,
        openai_api_key=settings.openai_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        input_cost_per_1m_usd=settings.llm_input_cost_per_1m_usd,
        output_cost_per_1m_usd=settings.llm_output_cost_per_1m_usd,
    )


def create_app(
    *,
    settings: Settings | None = None,
    backend: QueryBackend | None = None,
    llm: SQLGenerator | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    semantic_layer = load_semantic_layer(cfg.semantic_layer_path)
    resolved_backend = backend or _build_backend(cfg)
    resolved_llm = llm or _build_llm(cfg)
    cache = QueryCache(ttl_seconds=cfg.cache_ttl_seconds, max_entries=cfg.cache_max_entries)
    rate_limiter = TenantRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )
    metrics = MetricsCollector()
    logger = configure_audit_logger(cfg.log_level)

    service = GatewayService(
        semantic_layer=semantic_layer,
        backend=resolved_backend,
        llm=resolved_llm,
        cache=cache,
        rate_limiter=rate_limiter,
        metrics=metrics,
        logger=logger,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if backend is None:
            resolved_backend.close()

    app = FastAPI(
        title="Governed Text-to-SQL Eval Gateway",
        version="0.1.0",
        description=(
            "Read-only Text-to-SQL analytics API with semantic allowlists, sqlglot AST "
            "guardrails, FinOps cost caps, per-tenant rate limiting, and query-hash caching."
        ),
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.settings = cfg

    @app.get("/", include_in_schema=False)
    def demo_console() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Demo console asset not found.")
        return FileResponse(index_path, media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": service.backend.name,
            "dialect": service.backend.dialect,
            "llm_provider": service.llm.name,
            "llm_model": service.llm.model,
            "semantic_version_hash": service.semantic.version_hash(),
        }

    @app.get("/semantic")
    def semantic_summary() -> dict[str, Any]:
        return service.semantic.to_public_summary()

    @app.get("/metrics")
    def metrics_summary() -> dict[str, Any]:
        snap = service.metrics.snapshot()
        snap["cache_entries"] = service.cache.size()
        snap["rate_limit"] = {
            "max_requests": service.rate_limiter.max_requests,
            "window_seconds": service.rate_limiter.window_seconds,
        }
        return snap

    @app.get("/eval-report")
    def eval_report() -> dict[str, Any]:
        if not EVAL_REPORT_PATH.exists():
            return {"available": False, "message": "Run `python -m evals.run_eval` to generate."}
        data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        return {"available": True, "report": data}

    @app.post("/query")
    def run_query(
        payload: QueryRequest,
        request: Request,
        x_tenant_id: str | None = Header(default=None),
    ) -> JSONResponse:
        tenant_id = (payload.tenant_id or x_tenant_id or "demo-team").strip() or "demo-team"
        svc: GatewayService = request.app.state.service
        try:
            result = svc.ask(
                question=payload.question,
                tenant_id=tenant_id,
                bypass_cache=payload.bypass_cache,
            )
        except RateLimitExceededError as exc:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(exc.retry_after_seconds)},
                content={
                    "status": "rate_limited",
                    "blocked_reason": "rate_limit_exceeded",
                    "message": str(exc),
                    "retry_after_seconds": exc.retry_after_seconds,
                },
            )
        return JSONResponse(status_code=200, content=result)

    return app


app = create_app()
