"""SQL AST safety and FinOps complexity guardrails powered by `sqlglot`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import build_scope

from gateway.semantic import SemanticLayer

ALLOWED_ROOT_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except)

FORBIDDEN_NODE_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.TruncateTable,
    exp.Command,
    exp.Copy,
    exp.Grant,
    exp.Revoke,
    exp.Pragma,
    exp.Set,
    exp.Merge,
    exp.Into,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
)

FORBIDDEN_FUNCTIONS = {
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_ndjson",
    "read_ndjson_auto",
    "read_blob",
    "read_text",
    "glob",
    "sniff_csv",
    "sqlite_scan",
    "postgres_scan",
    "mysql_scan",
    "iceberg_scan",
    "delta_scan",
    "http_get",
    "load_extension",
}


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of validating and rewriting generated SQL."""

    allowed: bool
    safe_sql: str | None = None
    blocked_reason: str | None = None
    message: str = ""
    complexity_score: int = 0
    join_count: int = 0
    cte_count: int = 0
    subquery_count: int = 0
    window_count: int = 0
    limit_injected: bool = False
    limit_clamped: bool = False
    referenced_tables: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "blocked_reason": self.blocked_reason,
            "message": self.message,
            "complexity_score": self.complexity_score,
            "join_count": self.join_count,
            "cte_count": self.cte_count,
            "subquery_count": self.subquery_count,
            "window_count": self.window_count,
            "limit_injected": self.limit_injected,
            "limit_clamped": self.limit_clamped,
            "referenced_tables": self.referenced_tables,
        }


class SQLGuardrail:
    """Validates generated SQL against read-only, semantic allowlist, and FinOps rules."""

    def __init__(self, semantic_layer: SemanticLayer) -> None:
        self.semantic = semantic_layer
        self.gov = semantic_layer.governance

    def validate(self, raw_sql: str, dialect: str | None = None) -> GuardrailResult:
        target_dialect = dialect or self.semantic.warehouse_dialect
        sql = (raw_sql or "").strip()
        if not sql:
            return GuardrailResult(
                allowed=False,
                blocked_reason="empty_sql",
                message="Generated SQL is empty.",
            )

        # Strip outer markdown code fences defensively if an LLM returns them.
        if sql.startswith("```"):
            lines = sql.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            sql = "\n".join(lines).strip()

        try:
            parsed = sqlglot.parse(sql, read=target_dialect)
        except ParseError as exc:
            return GuardrailResult(
                allowed=False,
                blocked_reason="parse_error",
                message=f"SQL failed to parse: {exc}",
            )

        statements = [stmt for stmt in parsed if stmt is not None]
        if len(statements) == 0:
            return GuardrailResult(
                allowed=False,
                blocked_reason="empty_sql",
                message="No executable SQL statement found.",
            )
        if len(statements) > 1:
            return GuardrailResult(
                allowed=False,
                blocked_reason="multi_statement",
                message="Multiple SQL statements are forbidden; only a single SELECT is allowed.",
            )

        stmt = statements[0]
        if not isinstance(stmt, ALLOWED_ROOT_TYPES):
            return GuardrailResult(
                allowed=False,
                blocked_reason="forbidden_statement",
                message=f"Only SELECT statements are allowed (got {stmt.key.upper()}).",
            )

        for node in stmt.walk():
            if isinstance(node, FORBIDDEN_NODE_TYPES):
                return GuardrailResult(
                    allowed=False,
                    blocked_reason="forbidden_statement",
                    message=f"Forbidden SQL operation detected: {node.key.upper()}.",
                )

        # Block dangerous external reader / extension functions
        for func in stmt.find_all(exp.Anonymous, exp.Func):
            fname = (func.name or func.sql_name() or "").lower()
            if fname in FORBIDDEN_FUNCTIONS:
                return GuardrailResult(
                    allowed=False,
                    blocked_reason="forbidden_function",
                    message=f"Function '{fname}' is not permitted by gateway policy.",
                )

        # Collect CTE aliases so they aren't rejected as unknown physical tables
        cte_names = {
            cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name
        }

        # Enforce table and schema allowlists
        referenced_tables: list[str] = []
        for table in stmt.find_all(exp.Table):
            table_name = (table.name or "").lower()
            schema_name = (table.db or "").lower()
            catalog_name = (table.catalog or "").lower()

            if not table_name:
                continue

            if catalog_name:
                return GuardrailResult(
                    allowed=False,
                    blocked_reason="disallowed_table",
                    message=f"Cross-catalog reference '{table.sql()}' is not allowed.",
                )

            if schema_name and schema_name not in self.semantic.allowed_schemas:
                return GuardrailResult(
                    allowed=False,
                    blocked_reason="disallowed_table",
                    message=f"Schema '{schema_name}' is not in the approved schema allowlist.",
                )

            if table_name in cte_names and not schema_name:
                continue

            if table_name in self.semantic.blocked_tables:
                return GuardrailResult(
                    allowed=False,
                    blocked_reason="disallowed_table",
                    message=f"Table '{table_name}' is explicitly blocked by governance policy.",
                )

            if table_name not in self.semantic.allowed_tables:
                return GuardrailResult(
                    allowed=False,
                    blocked_reason="disallowed_table",
                    message=f"Table '{table_name}' is not in the semantic layer allowlist.",
                )

            if table_name not in referenced_tables:
                referenced_tables.append(table_name)

        # Block SELECT * and SELECT alias.* (COUNT(*) remains allowed)
        if self.gov.disallow_select_star and self._has_select_star(stmt):
            return GuardrailResult(
                allowed=False,
                blocked_reason="select_star",
                message="SELECT * is disallowed; specify approved columns explicitly.",
            )

        # Enforce column allowlist and restricted PII column denials
        col_error = self._validate_columns(stmt, cte_names)
        if col_error is not None:
            return col_error

        # FinOps complexity budget
        join_count = len(list(stmt.find_all(exp.Join)))
        cte_count = len(list(stmt.find_all(exp.CTE)))
        subquery_count = len(list(stmt.find_all(exp.Subquery)))
        window_count = len(list(stmt.find_all(exp.Window)))
        cross_joins = sum(
            1 for j in stmt.find_all(exp.Join) if (j.args.get("kind") or "").upper() == "CROSS"
        )
        distinct_count = sum(
            1 for s in stmt.find_all(exp.Select) if s.args.get("distinct") is not None
        )

        complexity_score = (
            join_count * 2
            + cte_count * 2
            + subquery_count * 2
            + window_count
            + cross_joins * 4
            + distinct_count
        )

        if join_count > self.gov.max_joins:
            return GuardrailResult(
                allowed=False,
                blocked_reason="complexity_budget_exceeded",
                message=f"Query uses {join_count} joins (max allowed: {self.gov.max_joins}).",
                complexity_score=complexity_score,
                join_count=join_count,
                cte_count=cte_count,
                subquery_count=subquery_count,
                window_count=window_count,
                referenced_tables=referenced_tables,
            )

        if cte_count > self.gov.max_ctes:
            return GuardrailResult(
                allowed=False,
                blocked_reason="complexity_budget_exceeded",
                message=f"Query uses {cte_count} CTEs (max allowed: {self.gov.max_ctes}).",
                complexity_score=complexity_score,
                join_count=join_count,
                cte_count=cte_count,
                subquery_count=subquery_count,
                window_count=window_count,
                referenced_tables=referenced_tables,
            )

        if subquery_count > self.gov.max_subqueries:
            return GuardrailResult(
                allowed=False,
                blocked_reason="complexity_budget_exceeded",
                message=(
                    f"Query uses {subquery_count} subqueries "
                    f"(max allowed: {self.gov.max_subqueries})."
                ),
                complexity_score=complexity_score,
                join_count=join_count,
                cte_count=cte_count,
                subquery_count=subquery_count,
                window_count=window_count,
                referenced_tables=referenced_tables,
            )

        if complexity_score > self.gov.max_complexity_score:
            return GuardrailResult(
                allowed=False,
                blocked_reason="complexity_budget_exceeded",
                message=(
                    f"Query complexity score {complexity_score} exceeds budget "
                    f"({self.gov.max_complexity_score})."
                ),
                complexity_score=complexity_score,
                join_count=join_count,
                cte_count=cte_count,
                subquery_count=subquery_count,
                window_count=window_count,
                referenced_tables=referenced_tables,
            )

        # Enforce or inject LIMIT on the outer statement
        stmt, limit_injected, limit_clamped = self._enforce_limit(stmt)
        safe_sql = stmt.sql(dialect=target_dialect)

        return GuardrailResult(
            allowed=True,
            safe_sql=safe_sql,
            blocked_reason=None,
            message="Passed AST, allowlist, and complexity guardrails.",
            complexity_score=complexity_score,
            join_count=join_count,
            cte_count=cte_count,
            subquery_count=subquery_count,
            window_count=window_count,
            limit_injected=limit_injected,
            limit_clamped=limit_clamped,
            referenced_tables=referenced_tables,
        )

    def _has_select_star(self, stmt: exp.Expression) -> bool:
        for select in stmt.find_all(exp.Select):
            for proj in select.expressions:
                if isinstance(proj, exp.Star):
                    return True
                if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                    return True
        return False

    def _validate_columns(
        self, stmt: exp.Expression, cte_names: set[str]
    ) -> GuardrailResult | None:
        allowed_by_table = self.semantic.allowed_columns_by_table
        restricted_by_table = self.semantic.restricted_columns_by_table

        try:
            root_scope = build_scope(stmt)
        except Exception:
            root_scope = None

        if root_scope is None:
            # Conservative fallback: ensure no restricted column name appears anywhere.
            all_restricted = (
                set().union(*restricted_by_table.values()) if restricted_by_table else set()
            )
            for col in stmt.find_all(exp.Column):
                col_name = col.name.lower()
                if col_name in all_restricted:
                    return GuardrailResult(
                        allowed=False,
                        blocked_reason="disallowed_column",
                        message=f"Column '{col_name}' is restricted and cannot be queried.",
                    )
            return None

        for scope in root_scope.traverse():
            # Map alias -> physical table name (None if source is a CTE or subquery)
            alias_to_table: dict[str, str | None] = {}
            physical_tables: list[str] = []
            has_derived_source = False

            for alias, source in scope.sources.items():
                alias_key = alias.lower()
                if isinstance(source, exp.Table):
                    tname = source.name.lower()
                    if tname in cte_names and not source.db:
                        alias_to_table[alias_key] = None
                        has_derived_source = True
                    else:
                        alias_to_table[alias_key] = tname
                        if tname not in physical_tables:
                            physical_tables.append(tname)
                else:
                    alias_to_table[alias_key] = None
                    has_derived_source = True

            # Output aliases defined in this SELECT (valid in GROUP BY / ORDER BY / HAVING)
            select_aliases: set[str] = set()
            if isinstance(scope.expression, exp.Select):
                for proj in scope.expression.expressions:
                    if isinstance(proj, exp.Alias) and proj.alias:
                        select_aliases.add(proj.alias.lower())

            for col in scope.columns:
                col_name = (col.name or "").lower()
                if not col_name or col_name == "*":
                    continue

                qualifier = (col.table or "").lower()
                if qualifier:
                    mapped_table = alias_to_table.get(qualifier)
                    if mapped_table is None:
                        # Either a CTE/derived alias or an outer-scope correlation
                        continue
                    restricted = restricted_by_table.get(mapped_table, set())
                    allowed = allowed_by_table.get(mapped_table, set())
                    if col_name in restricted:
                        return GuardrailResult(
                            allowed=False,
                            blocked_reason="disallowed_column",
                            message=(
                                f"Column '{mapped_table}.{col_name}' is restricted "
                                "(PII/policy protected)."
                            ),
                        )
                    if col_name not in allowed:
                        return GuardrailResult(
                            allowed=False,
                            blocked_reason="disallowed_column",
                            message=(
                                f"Column '{mapped_table}.{col_name}' is not in the "
                                "semantic layer allowlist."
                            ),
                        )
                else:
                    if col_name in select_aliases:
                        continue
                    # Immediately reject explicitly restricted columns on any table in scope
                    for tname in physical_tables:
                        if col_name in restricted_by_table.get(tname, set()):
                            return GuardrailResult(
                                allowed=False,
                                blocked_reason="disallowed_column",
                                message=(
                                    f"Column '{tname}.{col_name}' is restricted "
                                    "(PII/policy protected)."
                                ),
                            )
                    # When querying physical tables directly, verify column is allowlisted
                    if physical_tables and not has_derived_source:
                        union_allowed = set().union(
                            *(allowed_by_table.get(t, set()) for t in physical_tables)
                        )
                        if col_name not in union_allowed:
                            return GuardrailResult(
                                allowed=False,
                                blocked_reason="disallowed_column",
                                message=(
                                    f"Column '{col_name}' is not approved on table(s) "
                                    f"{', '.join(physical_tables)}."
                                ),
                            )

        return None

    def _enforce_limit(self, stmt: exp.Expression) -> tuple[exp.Expression, bool, bool]:
        limit_node = stmt.args.get("limit")
        if limit_node is None:
            return stmt.limit(self.gov.default_limit), True, False

        limit_expr = limit_node.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            value = int(limit_expr.this)
            if value > self.gov.max_limit:
                stmt.set("limit", exp.Limit(expression=exp.Literal.number(self.gov.max_limit)))
                return stmt, False, True
            if value < 0:
                stmt.set("limit", exp.Limit(expression=exp.Literal.number(self.gov.default_limit)))
                return stmt, False, True
            return stmt, False, False

        # Non-literal limit expressions are clamped conservatively
        stmt.set("limit", exp.Limit(expression=exp.Literal.number(self.gov.max_limit)))
        return stmt, False, True
