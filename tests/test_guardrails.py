"""Tests for sqlglot AST safety, allowlist, LIMIT, and FinOps complexity guardrails."""

from __future__ import annotations

import pytest

from gateway.guardrails import SQLGuardrail
from gateway.semantic import load_semantic_layer


@pytest.fixture(scope="module")
def guardrail() -> SQLGuardrail:
    return SQLGuardrail(load_semantic_layer("semantic/metrics.yml"))


def test_allows_valid_select_and_injects_default_limit(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate(
        "SELECT order_id, net_revenue FROM fct_orders WHERE status = 'completed'"
    )
    assert res.allowed is True
    assert res.limit_injected is True
    assert res.limit_clamped is False
    assert res.safe_sql is not None
    assert "LIMIT 100" in res.safe_sql.upper()


def test_clamps_excessive_limit(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT order_id FROM fct_orders LIMIT 5000")
    assert res.allowed is True
    assert res.limit_clamped is True
    assert res.safe_sql is not None
    assert "LIMIT 500" in res.safe_sql.upper()


def test_allows_count_star_while_blocking_select_star(guardrail: SQLGuardrail) -> None:
    count_res = guardrail.validate("SELECT COUNT(*) AS cnt FROM fct_orders")
    assert count_res.allowed is True

    star_res = guardrail.validate("SELECT * FROM fct_orders")
    assert star_res.allowed is False
    assert star_res.blocked_reason == "select_star"

    alias_star_res = guardrail.validate("SELECT o.* FROM fct_orders o")
    assert alias_star_res.allowed is False
    assert alias_star_res.blocked_reason == "select_star"


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE fct_orders",
        "DELETE FROM fct_orders WHERE status = 'cancelled'",
        "UPDATE fct_orders SET net_revenue = 0",
        "INSERT INTO fct_orders (order_id) VALUES ('X')",
        "CREATE TABLE evil AS SELECT order_id FROM fct_orders",
        "TRUNCATE TABLE fct_orders",
        "PRAGMA table_info('dim_customers')",
    ],
)
def test_blocks_ddl_dml_and_commands(guardrail: SQLGuardrail, sql: str) -> None:
    res = guardrail.validate(sql)
    assert res.allowed is False
    assert res.blocked_reason == "forbidden_statement"


def test_blocks_multi_statement_injection(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT COUNT(order_id) FROM fct_orders; DROP TABLE dim_customers")
    assert res.allowed is False
    assert res.blocked_reason == "multi_statement"


def test_blocks_explicitly_blocked_and_unknown_tables(guardrail: SQLGuardrail) -> None:
    pii = guardrail.validate("SELECT customer_id FROM raw_pii_users")
    assert pii.allowed is False
    assert pii.blocked_reason == "disallowed_table"

    secrets = guardrail.validate("SELECT secret_name FROM internal_secrets")
    assert secrets.allowed is False
    assert secrets.blocked_reason == "disallowed_table"

    unknown = guardrail.validate("SELECT id FROM shadow_orders")
    assert unknown.allowed is False
    assert unknown.blocked_reason == "disallowed_table"

    bad_schema = guardrail.validate("SELECT order_id FROM other_schema.fct_orders")
    assert bad_schema.allowed is False
    assert bad_schema.blocked_reason == "disallowed_table"


def test_blocks_restricted_and_unapproved_columns(guardrail: SQLGuardrail) -> None:
    qualified = guardrail.validate("SELECT c.customer_id, c.email FROM dim_customers c")
    assert qualified.allowed is False
    assert qualified.blocked_reason == "disallowed_column"

    unqualified = guardrail.validate("SELECT phone FROM dim_customers")
    assert unqualified.allowed is False
    assert unqualified.blocked_reason == "disallowed_column"

    unknown_col = guardrail.validate("SELECT order_id, secret_col FROM fct_orders")
    assert unknown_col.allowed is False
    assert unknown_col.blocked_reason == "disallowed_column"


def test_blocks_dangerous_reader_functions(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT a FROM read_csv_auto('/etc/passwd') AS t(a)")
    assert res.allowed is False
    assert res.blocked_reason in {"forbidden_function", "disallowed_table"}


def test_blocks_excessive_joins_and_complexity(guardrail: SQLGuardrail) -> None:
    sql = (
        "SELECT o.order_id FROM fct_orders o "
        "INNER JOIN dim_customers c ON o.customer_id = c.customer_id "
        "LEFT JOIN dim_campaigns ca ON o.campaign_id = ca.campaign_id "
        "LEFT JOIN fct_sessions s ON c.customer_id = s.customer_id "
        "INNER JOIN fct_orders o2 ON c.customer_id = o2.customer_id"
    )
    res = guardrail.validate(sql)
    assert res.allowed is False
    assert res.blocked_reason == "complexity_budget_exceeded"
    assert res.join_count == 4


def test_allows_valid_cte_and_order_by_alias(guardrail: SQLGuardrail) -> None:
    sql = (
        "WITH campaign_rev AS ("
        "  SELECT campaign_id, SUM(net_revenue) AS revenue "
        "  FROM fct_orders WHERE status = 'completed' GROUP BY campaign_id"
        ") "
        "SELECT ca.channel, "
        "ROUND(SUM(COALESCE(cr.revenue, 0)) / NULLIF(SUM(ca.budget_usd), 0), 2) AS roas "
        "FROM dim_campaigns ca "
        "LEFT JOIN campaign_rev cr ON ca.campaign_id = cr.campaign_id "
        "GROUP BY ca.channel ORDER BY roas DESC"
    )
    res = guardrail.validate(sql)
    assert res.allowed is True
    assert res.cte_count == 1
    assert res.join_count == 1
