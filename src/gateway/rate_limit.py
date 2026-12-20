"""Per-tenant sliding-window rate limiter."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class TenantRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by tenant ID."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, tenant_id: str) -> tuple[bool, int]:
        """Check and record a request for `tenant_id`.

        Returns `(allowed, retry_after_seconds)`.
        """
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets[tenant_id]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
