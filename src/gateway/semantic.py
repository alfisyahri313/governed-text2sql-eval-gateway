"""Semantic layer loader, validation, allowlists, and LLM prompt context builder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class GovernanceConfig(BaseModel):
    max_limit: int = Field(default=500, gt=0)
    default_limit: int = Field(default=100, gt=0)
    max_joins: int = Field(default=3, ge=0)
    max_ctes: int = Field(default=2, ge=0)
    max_subqueries: int = Field(default=2, ge=0)
    max_complexity_score: int = Field(default=12, gt=0)
    max_bytes_billed: int = Field(default=50_000_000, gt=0)
    disallow_select_star: bool = True
    allowed_schemas: list[str] = Field(default_factory=lambda: ["main"])
    blocked_tables: list[str] = Field(default_factory=list)


class ColumnSpec(BaseModel):
    type: str
    role: str = "dimension"
    description: str = ""


class TableSpec(BaseModel):
    description: str = ""
    grain: str = ""
    primary_key: str | None = None
    columns: dict[str, ColumnSpec]
    restricted_columns: list[str] = Field(default_factory=list)


class JoinSpec(BaseModel):
    name: str
    left_table: str
    right_table: str
    on_condition: str
    type: str = "inner"
    cardinality: str = "many_to_one"


class MetricSpec(BaseModel):
    description: str = ""
    formula: str
    base_table: str
    required_joins: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)


class SemanticLayer(BaseModel):
    version: int = 1
    warehouse_dialect: str = "duckdb"
    governance: GovernanceConfig = Field(default_factory=GovernanceConfig)
    tables: dict[str, TableSpec]
    joins: list[JoinSpec] = Field(default_factory=list)
    metrics: dict[str, MetricSpec] = Field(default_factory=dict)

    @property
    def allowed_tables(self) -> set[str]:
        return {name.lower() for name in self.tables}

    @property
    def blocked_tables(self) -> set[str]:
        return {name.lower() for name in self.governance.blocked_tables}

    @property
    def allowed_schemas(self) -> set[str]:
        return {name.lower() for name in self.governance.allowed_schemas}

    @property
    def allowed_columns_by_table(self) -> dict[str, set[str]]:
        return {
            table_name.lower(): {col_name.lower() for col_name in spec.columns}
            for table_name, spec in self.tables.items()
        }

    @property
    def restricted_columns_by_table(self) -> dict[str, set[str]]:
        return {
            table_name.lower(): {col_name.lower() for col_name in spec.restricted_columns}
            for table_name, spec in self.tables.items()
        }

    def version_hash(self) -> str:
        """Stable short hash for cache key invalidation when semantic YAML changes."""
        payload = self.model_dump_json(exclude_none=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    def validate_integrity(self) -> None:
        """Validate internal join and metric references against defined tables."""
        join_names = {j.name for j in self.joins}
        for join in self.joins:
            if join.left_table not in self.tables:
                raise ValueError(f"Join '{join.name}' references unknown table '{join.left_table}'")
            if join.right_table not in self.tables:
                raise ValueError(
                    f"Join '{join.name}' references unknown table '{join.right_table}'"
                )

        for metric_name, metric in self.metrics.items():
            if metric.base_table not in self.tables:
                raise ValueError(
                    f"Metric '{metric_name}' references unknown base_table '{metric.base_table}'"
                )
            for req in metric.required_joins:
                if req not in join_names:
                    raise ValueError(
                        f"Metric '{metric_name}' references unknown required_join '{req}'"
                    )

        for table_name, spec in self.tables.items():
            overlap = set(c.lower() for c in spec.columns) & set(
                c.lower() for c in spec.restricted_columns
            )
            if overlap:
                raise ValueError(
                    f"Table '{table_name}' lists column(s) as both allowed and restricted: "
                    f"{sorted(overlap)}"
                )

        if self.governance.default_limit > self.governance.max_limit:
            raise ValueError("governance.default_limit cannot exceed governance.max_limit")

    def render_prompt_context(self, dialect: str | None = None) -> str:
        """Render approved tables, columns, joins, and metric formulas for LLM prompts."""
        target_dialect = dialect or self.warehouse_dialect
        lines: list[str] = [
            f"Target SQL dialect: {target_dialect}",
            "Rules:",
            "- Return a single read-only SELECT statement (no DDL, DML, or multiple statements).",
            "- Use ONLY the approved tables and columns listed below.",
            "- Never use SELECT * ; project explicit columns only.",
            f"- Default LIMIT is {self.governance.default_limit} "
            f"(max {self.governance.max_limit}).",
            "- If the question is ambiguous, ask for clarification instead of guessing SQL.",
            "",
            "Approved tables and columns:",
        ]

        for table_name, spec in self.tables.items():
            lines.append(f"- {table_name} (grain: {spec.grain}): {spec.description}")
            for col_name, col in spec.columns.items():
                desc = f" — {col.description}" if col.description else ""
                lines.append(f"  - {col_name} ({col.type}, {col.role}){desc}")

        if self.joins:
            lines.append("")
            lines.append("Approved joins:")
            for join in self.joins:
                lines.append(
                    f"- {join.name}: {join.left_table} {join.type.upper()} JOIN "
                    f"{join.right_table} ON {join.on_condition} ({join.cardinality})"
                )

        if self.metrics:
            lines.append("")
            lines.append("Approved metric formulas:")
            for name, metric in self.metrics.items():
                syn = f" [aliases: {', '.join(metric.synonyms)}]" if metric.synonyms else ""
                lines.append(f"- {name}{syn}: {metric.description}")
                lines.append(f"  Formula: {metric.formula}")

        return "\n".join(lines)

    def to_public_summary(self) -> dict[str, Any]:
        """Serializable view exposed by GET /semantic."""
        return {
            "version": self.version,
            "version_hash": self.version_hash(),
            "warehouse_dialect": self.warehouse_dialect,
            "governance": self.governance.model_dump(),
            "tables": {
                name: {
                    "description": spec.description,
                    "grain": spec.grain,
                    "columns": {c: cs.model_dump() for c, cs in spec.columns.items()},
                    "restricted_columns": spec.restricted_columns,
                }
                for name, spec in self.tables.items()
            },
            "joins": [j.model_dump() for j in self.joins],
            "metrics": {name: m.model_dump() for name, m in self.metrics.items()},
        }


def load_semantic_layer(path: str | Path) -> SemanticLayer:
    """Load and validate the semantic layer YAML file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Semantic layer file not found: {file_path}")
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Semantic layer YAML must deserialize to a mapping.")
    layer = SemanticLayer.model_validate(raw)
    layer.validate_integrity()
    return layer
