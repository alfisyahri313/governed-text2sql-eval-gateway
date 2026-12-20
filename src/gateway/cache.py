"""In-memory TTL query-hash cache for repeat analytics questions."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")


def build_cache_key(
    *,
    tenant_id: str,
    question: str,
    schema_version: str,
    backend_name: str,
    provider_name: str,
) -> str:
    """Create a deterministic SHA-256 cache key scoped by tenant, schema, and backend."""
    normalized_q = _WHITESPACE_RE.sub(" ", question.strip().lower())
    raw = f"{tenant_id}|{schema_version}|{backend_name}|{provider_name}|{normalized_q}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class QueryCache:
    """Thread-safe LRU + TTL cache for governed query responses."""

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 256) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def get(self, key: str) -> dict[str, Any] | None:
        if self.ttl_seconds <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, payload = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return dict(payload)

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self.ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, dict(value))
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._store)
