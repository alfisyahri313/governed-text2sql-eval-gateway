"""Tests for semantic layer YAML loading, validation, and prompt context rendering."""

from __future__ import annotations

import pytest
import yaml

from gateway.semantic import load_semantic_layer


def test_loads_repo_semantic_layer() -> None:
    layer = load_semantic_layer("semantic/metrics.yml")
    assert {"fct_orders", "fct_sessions", "dim_customers", "dim_campaigns"} == layer.allowed_tables
    assert "raw_pii_users" in layer.blocked_tables
    assert "email" in layer.restricted_columns_by_table["dim_customers"]
    assert len(layer.version_hash()) == 12

    ctx = layer.render_prompt_context(dialect="duckdb")
    assert "fct_orders" in ctx
    assert "total_net_revenue" in ctx
    assert "orders_to_customers" in ctx
    # Restricted PII columns should never be advertised to the LLM prompt context
    assert "email (" not in ctx
    assert "phone (" not in ctx


def test_rejects_overlapping_allowed_and_restricted_columns(tmp_path) -> None:
    bad = {
        "version": 1,
        "tables": {
            "dim_customers": {
                "columns": {"email": {"type": "varchar"}},
                "restricted_columns": ["email"],
            }
        },
    }
    p = tmp_path / "bad.yml"
    p.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="both allowed and restricted"):
        load_semantic_layer(p)


def test_rejects_join_referencing_unknown_table(tmp_path) -> None:
    bad = {
        "version": 1,
        "tables": {"fct_orders": {"columns": {"order_id": {"type": "varchar"}}}},
        "joins": [
            {
                "name": "bad_join",
                "left_table": "fct_orders",
                "right_table": "missing_dim",
                "on_condition": "fct_orders.id = missing_dim.id",
            }
        ],
    }
    p = tmp_path / "bad_join.yml"
    p.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown table"):
        load_semantic_layer(p)


def test_rejects_default_limit_above_max_limit(tmp_path) -> None:
    bad = {
        "version": 1,
        "governance": {"default_limit": 1000, "max_limit": 500},
        "tables": {"fct_orders": {"columns": {"order_id": {"type": "varchar"}}}},
    }
    p = tmp_path / "bad_limit.yml"
    p.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="default_limit"):
        load_semantic_layer(p)
