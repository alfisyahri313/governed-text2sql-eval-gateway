"""Unit tests for the optional BigQuery backend adapter using a mocked client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from gateway.db.bigquery_backend import BigQueryBackend, BigQueryCostExceededError


@dataclass
class _FakeSchemaField:
    name: str


class _FakeRowIterator:
    def __init__(self, columns: list[str], rows: list[dict[str, Any]]) -> None:
        self.schema = [_FakeSchemaField(name=c) for c in columns]
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)


class _FakeJob:
    def __init__(
        self,
        *,
        total_bytes_processed: int,
        total_bytes_billed: int | None = None,
        columns: list[str] | None = None,
        rows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.total_bytes_processed = total_bytes_processed
        self.total_bytes_billed = total_bytes_billed
        self._columns = columns or []
        self._rows = rows or []

    def result(self) -> _FakeRowIterator:
        return _FakeRowIterator(self._columns, self._rows)


class _FakeBigQueryClient:
    def __init__(self, dry_run_bytes: int, rows: list[dict[str, Any]] | None = None) -> None:
        self.dry_run_bytes = dry_run_bytes
        self.rows = rows or []
        self.calls: list[dict[str, Any]] = []

    def query(self, sql: str, job_config: dict[str, Any], location: str) -> _FakeJob:
        self.calls.append({"sql": sql, "job_config": job_config, "location": location})
        if job_config["dry_run"]:
            return _FakeJob(total_bytes_processed=self.dry_run_bytes)
        cols = list(self.rows[0].keys()) if self.rows else []
        return _FakeJob(
            total_bytes_processed=self.dry_run_bytes,
            total_bytes_billed=self.dry_run_bytes,
            columns=cols,
            rows=self.rows,
        )


def test_bigquery_adapter_blocks_when_dry_run_exceeds_cap() -> None:
    fake = _FakeBigQueryClient(dry_run_bytes=120_000_000)
    bq = BigQueryBackend(project="demo-proj", max_bytes_billed=50_000_000, client=fake)

    est = bq.dry_run("SELECT order_id FROM fct_orders LIMIT 10")
    assert est.within_budget is False
    assert est.estimated_bytes == 120_000_000
    assert est.estimated_cost_usd > 0

    with pytest.raises(BigQueryCostExceededError):
        bq.execute("SELECT order_id FROM fct_orders LIMIT 10")
    # Only dry-run queries should have been submitted
    assert all(c["job_config"]["dry_run"] is True for c in fake.calls)


def test_bigquery_adapter_executes_when_within_budget() -> None:
    fake = _FakeBigQueryClient(
        dry_run_bytes=10_000_000,
        rows=[{"region": "NA", "total_net_revenue": 1234.5}],
    )
    bq = BigQueryBackend(project="demo-proj", max_bytes_billed=50_000_000, client=fake)

    res = bq.execute("SELECT region, total_net_revenue FROM summary LIMIT 10")
    assert res.columns == ["region", "total_net_revenue"]
    assert res.rows == [["NA", 1234.5]]
    assert res.bytes_processed == 10_000_000
    assert len(fake.calls) == 2
    assert fake.calls[0]["job_config"]["dry_run"] is True
    assert fake.calls[1]["job_config"]["dry_run"] is False
    assert fake.calls[1]["job_config"]["maximum_bytes_billed"] == 50_000_000
