"""Optional BigQuery backend adapter enforcing `maximum_bytes_billed` via dry-run."""

from __future__ import annotations

import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from gateway.db.base import DryRunEstimate, QueryExecutionError, QueryResult

# BigQuery on-demand list price: ~$6.25 per TiB (1,099,511,627,776 bytes)
BIGQUERY_USD_PER_TIB = 6.25
BYTES_PER_TIB = 1024**4


class BigQueryCostExceededError(QueryExecutionError):
    """Raised when a BigQuery dry-run exceeds the configured bytes-billed cap."""


def _normalize_cell(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


class BigQueryBackend:
    """Pluggable BigQuery adapter with dry-run byte estimation and hard billing cap.

    Install the optional extra to use against a real GCP project:
        pip install -e ".[bigquery]"

    In tests, inject a mocked `client` matching the `google.cloud.bigquery.Client` interface.
    """

    name = "bigquery"
    dialect = "bigquery"

    def __init__(
        self,
        project: str | None = None,
        dataset: str = "analytics",
        location: str = "US",
        max_bytes_billed: int = 50_000_000,
        client: Any | None = None,
    ) -> None:
        self.project = project
        self.dataset = dataset
        self.location = location
        self.max_bytes_billed = max_bytes_billed
        self._client = client

    def _get_client_and_bq(self) -> tuple[Any, Any]:
        try:
            from google.cloud import bigquery  # type: ignore[import-not-found]
        except ImportError as exc:
            raise QueryExecutionError(
                "BigQuery extra is not installed. Run: pip install -e '.[bigquery]'"
            ) from exc

        if self._client is None:
            self._client = bigquery.Client(project=self.project, location=self.location)
        return self._client, bigquery

    def _make_job_config(self, bigquery_mod: Any | None, *, dry_run: bool) -> Any:
        if bigquery_mod is not None:
            return bigquery_mod.QueryJobConfig(
                dry_run=dry_run,
                use_query_cache=not dry_run,
                maximum_bytes_billed=self.max_bytes_billed,
            )
        # Allows unit tests with duck-typed fake clients without installing google-cloud-bigquery.
        return {
            "dry_run": dry_run,
            "use_query_cache": not dry_run,
            "maximum_bytes_billed": self.max_bytes_billed,
        }

    def dry_run(self, sql: str) -> DryRunEstimate:
        """Run a free BigQuery dry-run to estimate bytes scanned before execution."""
        if self._client is not None:
            client = self._client
            job_config = self._make_job_config(None, dry_run=True)
        else:
            client, bq_mod = self._get_client_and_bq()
            job_config = self._make_job_config(bq_mod, dry_run=True)

        try:
            job = client.query(sql, job_config=job_config, location=self.location)
            estimated_bytes = int(getattr(job, "total_bytes_processed", 0) or 0)
        except Exception as exc:
            raise QueryExecutionError(f"BigQuery dry-run failed: {exc}") from exc

        estimated_cost = (estimated_bytes / BYTES_PER_TIB) * BIGQUERY_USD_PER_TIB
        within_budget = estimated_bytes <= self.max_bytes_billed
        return DryRunEstimate(
            estimated_bytes=estimated_bytes,
            estimated_cost_usd=round(estimated_cost, 6),
            plan_summary=f"BigQuery dry-run estimates {estimated_bytes:,} bytes processed.",
            within_budget=within_budget,
            metadata={
                "backend": "bigquery",
                "project": self.project,
                "dataset": self.dataset,
                "max_bytes_billed": self.max_bytes_billed,
            },
        )

    def execute(self, sql: str) -> QueryResult:
        """Enforce dry-run cap and execute the query with `maximum_bytes_billed`."""
        estimate = self.dry_run(sql)
        if not estimate.within_budget:
            raise BigQueryCostExceededError(
                f"Estimated scan {estimate.estimated_bytes:,} bytes exceeds "
                f"maximum_bytes_billed={self.max_bytes_billed:,}."
            )

        if self._client is not None:
            client = self._client
            job_config = self._make_job_config(None, dry_run=False)
        else:
            client, bq_mod = self._get_client_and_bq()
            job_config = self._make_job_config(bq_mod, dry_run=False)

        start = time.perf_counter()
        try:
            job = client.query(sql, job_config=job_config, location=self.location)
            row_iter = job.result()
            rows_raw = list(row_iter)
            schema = getattr(row_iter, "schema", None)
            if schema:
                columns = [field.name for field in schema]
            elif rows_raw and hasattr(rows_raw[0], "keys"):
                columns = list(rows_raw[0].keys())
            else:
                columns = []
            bytes_processed = int(
                getattr(job, "total_bytes_billed", None) or estimate.estimated_bytes or 0
            )
        except Exception as exc:
            raise QueryExecutionError(f"BigQuery execution failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        rows: list[list[Any]] = []
        for row in rows_raw:
            if hasattr(row, "values"):
                rows.append([_normalize_cell(v) for v in row.values()])
            else:
                rows.append([_normalize_cell(v) for v in row])

        cost_usd = (bytes_processed / BYTES_PER_TIB) * BIGQUERY_USD_PER_TIB
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            execution_ms=round(elapsed_ms, 3),
            bytes_processed=bytes_processed,
            estimated_cost_usd=round(cost_usd, 6),
        )

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
