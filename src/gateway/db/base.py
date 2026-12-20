"""Common protocol and result types for query execution backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class QueryExecutionError(RuntimeError):
    """Raised when a governed query fails during dry-run or execution."""


@dataclass(frozen=True)
class DryRunEstimate:
    """Estimated query execution cost prior to running against the warehouse."""

    estimated_bytes: int | None = None
    estimated_cost_usd: float = 0.0
    plan_summary: str = ""
    within_budget: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryResult:
    """Normalized result rows returned by a query backend."""

    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    execution_ms: float
    bytes_processed: int | None = None
    estimated_cost_usd: float = 0.0


class QueryBackend(Protocol):
    """Pluggable SQL warehouse backend interface."""

    name: str
    dialect: str

    def dry_run(self, sql: str) -> DryRunEstimate:
        """Estimate query cost / validate execution plan without returning rows."""

    def execute(self, sql: str) -> QueryResult:
        """Execute a validated read-only SQL query and return normalized rows."""

    def close(self) -> None:
        """Release underlying database resources."""
