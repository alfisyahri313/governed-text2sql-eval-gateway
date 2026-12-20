"""Tests for TTL query-hash caching and per-tenant sliding-window rate limiting."""

from __future__ import annotations

import time

from gateway.cache import QueryCache, build_cache_key
from gateway.rate_limit import TenantRateLimiter


def test_cache_key_normalizes_whitespace_and_isolates_tenant() -> None:
    k1 = build_cache_key(
        tenant_id="team-a",
        question="Total   net revenue?",
        schema_version="abc123",
        backend_name="duckdb",
        provider_name="mock",
    )
    k2 = build_cache_key(
        tenant_id="team-a",
        question="  total net revenue? ",
        schema_version="abc123",
        backend_name="duckdb",
        provider_name="mock",
    )
    k_other_tenant = build_cache_key(
        tenant_id="team-b",
        question="Total net revenue?",
        schema_version="abc123",
        backend_name="duckdb",
        provider_name="mock",
    )
    k_other_schema = build_cache_key(
        tenant_id="team-a",
        question="Total net revenue?",
        schema_version="def456",
        backend_name="duckdb",
        provider_name="mock",
    )
    assert k1 == k2
    assert k1 != k_other_tenant
    assert k1 != k_other_schema


def test_cache_lru_eviction_and_ttl_expiry() -> None:
    cache = QueryCache(ttl_seconds=1, max_entries=2)
    cache.set("k1", {"v": 1})
    cache.set("k2", {"v": 2})
    assert cache.get("k1") == {"v": 1}  # touches k1 -> k2 becomes LRU
    cache.set("k3", {"v": 3})
    assert cache.get("k2") is None
    assert cache.get("k1") == {"v": 1}
    assert cache.get("k3") == {"v": 3}

    time.sleep(1.05)
    assert cache.get("k1") is None


def test_rate_limiter_enforces_per_tenant_quota() -> None:
    limiter = TenantRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.allow("tenant-a") == (True, 0)
    assert limiter.allow("tenant-a") == (True, 0)
    allowed, retry_after = limiter.allow("tenant-a")
    assert allowed is False
    assert retry_after >= 1

    # Other tenant has an independent quota
    assert limiter.allow("tenant-b") == (True, 0)
