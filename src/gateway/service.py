"""Core orchestration pipeline tying together governance, FinOps, caching, and audit."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from gateway.cache import QueryCache, build_cache_key
from gateway.db.base import QueryBackend, QueryExecutionError
from gateway.db.bigquery_backend import BigQueryCostExceededError
from gateway.guardrails import SQLGuardrail
from gateway.llm.base import SQLGenerator
from gateway.rate_limit import TenantRateLimiter
from gateway.semantic import SemanticLayer
from gateway.telemetry import AuditEvent, MetricsCollector


class RateLimitExceededError(RuntimeError):
    """Raised when a tenant exceeds its configured request quota."""

    def __init__(self, tenant_id: str, retry_after_seconds: int) -> None:
        super().__init__(f"Rate limit exceeded for tenant '{tenant_id}'.")
        self.tenant_id = tenant_id
        self.retry_after_seconds = retry_after_seconds


class GatewayService:
    """Executes the governed Text-to-SQL lifecycle end-to-end."""

    def __init__(
        self,
        *,
        semantic_layer: SemanticLayer,
        backend: QueryBackend,
        llm: SQLGenerator,
        cache: QueryCache,
        rate_limiter: TenantRateLimiter,
        metrics: MetricsCollector,
        logger: logging.Logger | None = None,
    ) -> None:
        self.semantic = semantic_layer
        self.backend = backend
        self.llm = llm
        self.guardrail = SQLGuardrail(semantic_layer)
        self.cache = cache
        self.rate_limiter = rate_limiter
        self.metrics = metrics
        self.logger = logger
        self._schema_hash = semantic_layer.version_hash()

    def ask(
        self,
        *,
        question: str,
        tenant_id: str = "default",
        bypass_cache: bool = False,
        enforce_rate_limit: bool = True,
    ) -> dict[str, Any]:
        request_id = str(uuid.uuid4())[:12]
        start = time.perf_counter()

        if enforce_rate_limit:
            allowed, retry_after = self.rate_limiter.allow(tenant_id)
            if not allowed:
                latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                self.metrics.record(
                    AuditEvent(
                        request_id=request_id,
                        timestamp=AuditEvent.now_iso(),
                        tenant_id=tenant_id,
                        question=question,
                        status="rate_limited",
                        cache_hit=False,
                        backend=self.backend.name,
                        llm_provider=self.llm.name,
                        generated_sql=None,
                        executed_sql=None,
                        blocked_reason="rate_limit_exceeded",
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        latency_ms=latency_ms,
                    ),
                    logger=self.logger,
                )
                raise RateLimitExceededError(tenant_id=tenant_id, retry_after_seconds=retry_after)

        cache_key = build_cache_key(
            tenant_id=tenant_id,
            question=question,
            schema_version=self._schema_hash,
            backend_name=self.backend.name,
            provider_name=self.llm.name,
        )

        if not bypass_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                response = dict(cached)
                response["request_id"] = request_id
                response["cache_hit"] = True
                response["latency_ms"] = latency_ms
                response["usage"] = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "model": self.llm.model,
                    "provider": self.llm.name,
                }
                self.metrics.record(
                    AuditEvent(
                        request_id=request_id,
                        timestamp=AuditEvent.now_iso(),
                        tenant_id=tenant_id,
                        question=question,
                        status=response["status"],
                        cache_hit=True,
                        backend=self.backend.name,
                        llm_provider=self.llm.name,
                        generated_sql=response.get("generated_sql"),
                        executed_sql=response.get("executed_sql"),
                        blocked_reason=response.get("blocked_reason"),
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        latency_ms=latency_ms,
                        row_count=response.get("row_count", 0),
                    ),
                    logger=self.logger,
                )
                return response

        semantic_context = self.semantic.render_prompt_context(dialect=self.backend.dialect)
        gen = self.llm.generate(
            question=question,
            semantic_context=semantic_context,
            dialect=self.backend.dialect,
        )

        if gen.action == "clarify":
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            response = {
                "request_id": request_id,
                "status": "clarify",
                "tenant_id": tenant_id,
                "question": question,
                "cache_hit": False,
                "backend": self.backend.name,
                "generated_sql": None,
                "executed_sql": None,
                "clarification_prompt": gen.clarification_prompt,
                "blocked_reason": None,
                "message": "Clarification requested before generating SQL.",
                "columns": [],
                "rows": [],
                "row_count": 0,
                "guardrails": None,
                "dry_run": None,
                "usage": {
                    "prompt_tokens": gen.prompt_tokens,
                    "completion_tokens": gen.completion_tokens,
                    "estimated_cost_usd": gen.estimated_cost_usd,
                    "model": gen.model,
                    "provider": gen.provider,
                },
                "latency_ms": latency_ms,
            }
            self.cache.set(cache_key, response)
            self.metrics.record(
                AuditEvent(
                    request_id=request_id,
                    timestamp=AuditEvent.now_iso(),
                    tenant_id=tenant_id,
                    question=question,
                    status="clarify",
                    cache_hit=False,
                    backend=self.backend.name,
                    llm_provider=gen.provider,
                    generated_sql=None,
                    executed_sql=None,
                    blocked_reason=None,
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                    latency_ms=latency_ms,
                ),
                logger=self.logger,
            )
            return response

        raw_sql = gen.sql or ""
        gr = self.guardrail.validate(raw_sql, dialect=self.backend.dialect)
        if not gr.allowed or gr.safe_sql is None:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            response = {
                "request_id": request_id,
                "status": "blocked",
                "tenant_id": tenant_id,
                "question": question,
                "cache_hit": False,
                "backend": self.backend.name,
                "generated_sql": raw_sql,
                "executed_sql": None,
                "clarification_prompt": None,
                "blocked_reason": gr.blocked_reason,
                "message": gr.message,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "guardrails": gr.to_metadata(),
                "dry_run": None,
                "usage": {
                    "prompt_tokens": gen.prompt_tokens,
                    "completion_tokens": gen.completion_tokens,
                    "estimated_cost_usd": gen.estimated_cost_usd,
                    "model": gen.model,
                    "provider": gen.provider,
                },
                "latency_ms": latency_ms,
            }
            self.cache.set(cache_key, response)
            self.metrics.record(
                AuditEvent(
                    request_id=request_id,
                    timestamp=AuditEvent.now_iso(),
                    tenant_id=tenant_id,
                    question=question,
                    status="blocked",
                    cache_hit=False,
                    backend=self.backend.name,
                    llm_provider=gen.provider,
                    generated_sql=raw_sql,
                    executed_sql=None,
                    blocked_reason=gr.blocked_reason,
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                    latency_ms=latency_ms,
                ),
                logger=self.logger,
            )
            return response

        # Preflight dry-run budget check + execution
        dry_run_info: dict[str, Any] | None = None
        try:
            estimate = self.backend.dry_run(gr.safe_sql)
            dry_run_info = {
                "estimated_bytes": estimate.estimated_bytes,
                "estimated_cost_usd": estimate.estimated_cost_usd,
                "within_budget": estimate.within_budget,
                "plan_summary": estimate.plan_summary,
            }
            if not estimate.within_budget:
                raise BigQueryCostExceededError(
                    f"Dry-run estimated {estimate.estimated_bytes} bytes exceeds budget."
                )
            result = self.backend.execute(gr.safe_sql)
        except BigQueryCostExceededError as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            response = {
                "request_id": request_id,
                "status": "blocked",
                "tenant_id": tenant_id,
                "question": question,
                "cache_hit": False,
                "backend": self.backend.name,
                "generated_sql": raw_sql,
                "executed_sql": None,
                "clarification_prompt": None,
                "blocked_reason": "cost_budget_exceeded",
                "message": str(exc),
                "columns": [],
                "rows": [],
                "row_count": 0,
                "guardrails": gr.to_metadata(),
                "dry_run": dry_run_info,
                "usage": {
                    "prompt_tokens": gen.prompt_tokens,
                    "completion_tokens": gen.completion_tokens,
                    "estimated_cost_usd": gen.estimated_cost_usd,
                    "model": gen.model,
                    "provider": gen.provider,
                },
                "latency_ms": latency_ms,
            }
            self.metrics.record(
                AuditEvent(
                    request_id=request_id,
                    timestamp=AuditEvent.now_iso(),
                    tenant_id=tenant_id,
                    question=question,
                    status="blocked",
                    cache_hit=False,
                    backend=self.backend.name,
                    llm_provider=gen.provider,
                    generated_sql=raw_sql,
                    executed_sql=None,
                    blocked_reason="cost_budget_exceeded",
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                    latency_ms=latency_ms,
                ),
                logger=self.logger,
            )
            return response
        except QueryExecutionError as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            response = {
                "request_id": request_id,
                "status": "error",
                "tenant_id": tenant_id,
                "question": question,
                "cache_hit": False,
                "backend": self.backend.name,
                "generated_sql": raw_sql,
                "executed_sql": gr.safe_sql,
                "clarification_prompt": None,
                "blocked_reason": "execution_error",
                "message": str(exc),
                "columns": [],
                "rows": [],
                "row_count": 0,
                "guardrails": gr.to_metadata(),
                "dry_run": dry_run_info,
                "usage": {
                    "prompt_tokens": gen.prompt_tokens,
                    "completion_tokens": gen.completion_tokens,
                    "estimated_cost_usd": gen.estimated_cost_usd,
                    "model": gen.model,
                    "provider": gen.provider,
                },
                "latency_ms": latency_ms,
            }
            self.metrics.record(
                AuditEvent(
                    request_id=request_id,
                    timestamp=AuditEvent.now_iso(),
                    tenant_id=tenant_id,
                    question=question,
                    status="error",
                    cache_hit=False,
                    backend=self.backend.name,
                    llm_provider=gen.provider,
                    generated_sql=raw_sql,
                    executed_sql=gr.safe_sql,
                    blocked_reason="execution_error",
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                    latency_ms=latency_ms,
                ),
                logger=self.logger,
            )
            return response

        total_cost = round(gen.estimated_cost_usd + result.estimated_cost_usd, 6)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        response = {
            "request_id": request_id,
            "status": "ok",
            "tenant_id": tenant_id,
            "question": question,
            "cache_hit": False,
            "backend": self.backend.name,
            "generated_sql": raw_sql,
            "executed_sql": gr.safe_sql,
            "clarification_prompt": None,
            "blocked_reason": None,
            "message": gr.message,
            "columns": result.columns,
            "rows": result.rows,
            "row_count": result.row_count,
            "guardrails": gr.to_metadata(),
            "dry_run": dry_run_info,
            "usage": {
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "estimated_cost_usd": total_cost,
                "query_cost_usd": result.estimated_cost_usd,
                "execution_ms": result.execution_ms,
                "model": gen.model,
                "provider": gen.provider,
            },
            "latency_ms": latency_ms,
        }
        self.cache.set(cache_key, response)
        self.metrics.record(
            AuditEvent(
                request_id=request_id,
                timestamp=AuditEvent.now_iso(),
                tenant_id=tenant_id,
                question=question,
                status="ok",
                cache_hit=False,
                backend=self.backend.name,
                llm_provider=gen.provider,
                generated_sql=raw_sql,
                executed_sql=gr.safe_sql,
                blocked_reason=None,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                estimated_cost_usd=total_cost,
                latency_ms=latency_ms,
                row_count=result.row_count,
            ),
            logger=self.logger,
        )
        return response
