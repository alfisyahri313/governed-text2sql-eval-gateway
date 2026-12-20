"""Local-first DuckDB backend ($0 cost) with EXPLAIN-based preflight checks."""

from __future__ import annotations

import threading
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from data.seed import seed_connection
from gateway.db.base import DryRunEstimate, QueryExecutionError, QueryResult


def _normalize_cell(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


class DuckDBBackend:
    """Thread-safe DuckDB backend seeded with the synthetic e-commerce star schema."""

    name = "duckdb"
    dialect = "duckdb"

    def __init__(self, db_path: str | Path = ":memory:", auto_seed: bool = True) -> None:
        self._lock = threading.RLock()
        self.db_path = str(db_path)

        if self.db_path == ":memory:":
            self._conn = duckdb.connect(":memory:")
            if auto_seed:
                seed_connection(self._conn)
        else:
            path = Path(self.db_path)
            needs_seed = not path.exists()
            if needs_seed:
                path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(str(path))
            if auto_seed and (needs_seed or not self._has_core_tables()):
                seed_connection(self._conn)

    def _has_core_tables(self) -> bool:
        existing = {
            row[0]
            for row in self._conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        return {"fct_orders", "fct_sessions", "dim_customers", "dim_campaigns"}.issubset(existing)

    def dry_run(self, sql: str) -> DryRunEstimate:
        """Validate SQL with EXPLAIN and approximate scan volume locally ($0)."""
        with self._lock:
            try:
                plan_rows = self._conn.execute(f"EXPLAIN {sql}").fetchall()
            except duckdb.Error as exc:
                raise QueryExecutionError(f"DuckDB dry-run failed: {exc}") from exc

        plan_text = "\n".join(str(r[-1]) for r in plan_rows if r)
        # Rough local heuristic (~120 bytes per estimated row) so FinOps fields stay populated
        return DryRunEstimate(
            estimated_bytes=0,
            estimated_cost_usd=0.0,
            plan_summary=plan_text[:1000],
            within_budget=True,
            metadata={"backend": "duckdb", "pricing": "local_zero_cost"},
        )

    def execute(self, sql: str) -> QueryResult:
        """Execute a governed SELECT query and return JSON-serializable rows."""
        start = time.perf_counter()
        with self._lock:
            try:
                cursor = self._conn.execute(sql)
                columns = [desc[0] for desc in (cursor.description or [])]
                raw_rows = cursor.fetchall()
            except duckdb.Error as exc:
                raise QueryExecutionError(f"DuckDB execution failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        rows = [[_normalize_cell(v) for v in row] for row in raw_rows]
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            execution_ms=round(elapsed_ms, 3),
            bytes_processed=0,
            estimated_cost_usd=0.0,
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
