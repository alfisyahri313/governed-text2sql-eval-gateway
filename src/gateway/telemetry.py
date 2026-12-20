"""Structured JSON audit logging and in-memory `/metrics` summary collector."""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any


def configure_audit_logger(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("gateway.audit")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (0-100) for latency reporting."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    k = (len(ordered) - 1) * (pct / 100.0)
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    frac = k - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * frac, 3)


@dataclass
class AuditEvent:
    request_id: str
    timestamp: str
    tenant_id: str
    question: str
    status: str  # ok | blocked | clarify | rate_limited | error
    cache_hit: bool
    backend: str
    llm_provider: str
    generated_sql: str | None
    executed_sql: str | None
    blocked_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    row_count: int = 0

    @classmethod
    def now_iso(cls) -> str:
        return datetime.now(UTC).isoformat()


class MetricsCollector:
    """Thread-safe rolling metrics and recent audit trail for `/metrics`."""

    def __init__(self, recent_limit: int = 25) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.status_counts: Counter[str] = Counter()
        self.blocked_reasons: Counter[str] = Counter()
        self.cache_hits = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_estimated_cost_usd = 0.0
        self.latencies_ms: list[float] = []
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=recent_limit)

    def record(self, event: AuditEvent, logger: logging.Logger | None = None) -> None:
        payload = asdict(event)
        with self._lock:
            self.total_requests += 1
            self.status_counts[event.status] += 1
            if event.blocked_reason:
                self.blocked_reasons[event.blocked_reason] += 1
            if event.cache_hit:
                self.cache_hits += 1
            self.total_prompt_tokens += event.prompt_tokens
            self.total_completion_tokens += event.completion_tokens
            self.total_estimated_cost_usd += event.estimated_cost_usd
            self.latencies_ms.append(event.latency_ms)
            if len(self.latencies_ms) > 2000:
                self.latencies_ms = self.latencies_ms[-2000:]
            self.recent_events.appendleft(
                {
                    "request_id": event.request_id,
                    "timestamp": event.timestamp,
                    "tenant_id": event.tenant_id,
                    "question": event.question,
                    "status": event.status,
                    "cache_hit": event.cache_hit,
                    "blocked_reason": event.blocked_reason,
                    "estimated_cost_usd": round(event.estimated_cost_usd, 6),
                    "latency_ms": round(event.latency_ms, 2),
                }
            )
        if logger is not None:
            logger.info(json.dumps(payload, ensure_ascii=False))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = self.total_requests
            hit_rate = round(self.cache_hits / total, 4) if total else 0.0
            return {
                "total_requests": total,
                "status_counts": dict(self.status_counts),
                "blocked_reasons": dict(self.blocked_reasons),
                "cache_hits": self.cache_hits,
                "cache_hit_rate": hit_rate,
                "tokens": {
                    "prompt": self.total_prompt_tokens,
                    "completion": self.total_completion_tokens,
                    "total": self.total_prompt_tokens + self.total_completion_tokens,
                },
                "total_estimated_cost_usd": round(self.total_estimated_cost_usd, 6),
                "latency_ms": {
                    "p50": percentile(self.latencies_ms, 50),
                    "p95": percentile(self.latencies_ms, 95),
                },
                "recent_requests": list(self.recent_events),
            }
