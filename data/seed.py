"""Deterministic synthetic e-commerce star schema loader for DuckDB.

Also seeds restricted PII columns (`dim_customers.email`, `dim_customers.phone`) and
blocked tables (`raw_pii_users`, `internal_secrets`) so guardrail tests and evals
prove real allowlist enforcement rather than failing only on missing objects.
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import duckdb

SEED_VALUE = 42
AS_OF_DATE = date(2025, 12, 31)
START_DATE = date(2025, 1, 1)

REGIONS = ["NA", "EU", "APAC", "LATAM"]
REGION_WEIGHTS = [0.42, 0.28, 0.18, 0.12]
TIERS = ["standard", "plus", "vip"]
TIER_WEIGHTS = [0.60, 0.27, 0.13]
DEVICES = ["desktop", "mobile", "tablet"]
DEVICE_WEIGHTS = [0.48, 0.42, 0.10]

CAMPAIGNS = [
    ("CMP-001", "Search Brand Q1-Q2", "paid_search", 18000.0, date(2025, 1, 1), date(2025, 6, 30)),
    (
        "CMP-002",
        "Search Non-Brand H2",
        "paid_search",
        24000.0,
        date(2025, 7, 1),
        date(2025, 12, 31),
    ),
    ("CMP-003", "Spring Email Winback", "email", 4500.0, date(2025, 3, 1), date(2025, 5, 31)),
    ("CMP-004", "Holiday Email Launch", "email", 6000.0, date(2025, 10, 15), date(2025, 12, 31)),
    ("CMP-005", "Paid Social Prospecting", "social", 22000.0, date(2025, 2, 1), date(2025, 8, 31)),
    ("CMP-006", "Paid Social Retargeting", "social", 14000.0, date(2025, 9, 1), date(2025, 12, 31)),
    ("CMP-007", "Organic SEO Evergreen", "organic", 3000.0, date(2025, 1, 1), date(2025, 12, 31)),
    ("CMP-008", "Summer Creator Push", "social", 12000.0, date(2025, 6, 1), date(2025, 8, 31)),
]


def _random_date_between(rng: random.Random, start: date, end: date) -> date:
    span = max((end - start).days, 0)
    return start + timedelta(days=rng.randint(0, span))


def build_synthetic_rows(seed: int = SEED_VALUE) -> dict[str, list[tuple]]:
    rng = random.Random(seed)

    # dim_customers (180 customers)
    customers: list[tuple] = []
    customer_meta: dict[str, tuple[date, str, str]] = {}
    for idx in range(1, 181):
        cid = f"CUST-{idx:04d}"
        signup = _random_date_between(rng, date(2024, 3, 1), date(2025, 11, 15))
        region = rng.choices(REGIONS, weights=REGION_WEIGHTS, k=1)[0]
        tier = rng.choices(TIERS, weights=TIER_WEIGHTS, k=1)[0]
        email = f"customer_{idx:04d}@example.invalid"
        phone = f"+1-555-01{idx:04d}"
        customers.append((cid, signup, region, tier, email, phone))
        customer_meta[cid] = (signup, region, tier)

    # dim_campaigns
    campaigns = list(CAMPAIGNS)
    campaign_ids = [c[0] for c in campaigns]

    # Helpers to pick a campaign active on a given date
    def pick_campaign(dt: date, allow_null: bool = True) -> str | None:
        if allow_null and rng.random() < 0.14:
            return None
        active = [c[0] for c in campaigns if c[4] <= dt <= c[5]]
        return rng.choice(active) if active else rng.choice(campaign_ids)

    tier_spend_mult = {"standard": 1.0, "plus": 1.35, "vip": 1.9}
    channel_conv_bonus = {
        "email": 0.24,
        "paid_search": 0.18,
        "organic": 0.15,
        "social": 0.10,
        None: 0.08,
    }
    campaign_channel = {c[0]: c[2] for c in campaigns}

    # fct_sessions (1,400 sessions across 2025)
    sessions: list[tuple] = []
    orders: list[tuple] = []
    order_seq = 1

    for s_idx in range(1, 1401):
        sid = f"SES-{s_idx:05d}"
        # Slightly higher traffic in Q4 to create realistic seasonality
        if rng.random() < 0.34:
            s_date = _random_date_between(rng, date(2025, 10, 1), AS_OF_DATE)
        else:
            s_date = _random_date_between(rng, START_DATE, date(2025, 9, 30))

        is_anonymous = rng.random() < 0.28
        if is_anonymous:
            cid = None
        else:
            eligible = [k for k, (su, _, _) in customer_meta.items() if su <= s_date]
            cid = rng.choice(eligible) if eligible else None

        camp_id = pick_campaign(s_date, allow_null=True)
        device = rng.choices(DEVICES, weights=DEVICE_WEIGHTS, k=1)[0]
        base_conv = channel_conv_bonus[campaign_channel.get(camp_id)]
        if device == "desktop":
            base_conv += 0.03
        converted = cid is not None and rng.random() < base_conv
        duration = rng.randint(45, 780) if not converted else rng.randint(150, 1100)

        sessions.append((sid, cid, camp_id, s_date, device, converted, duration))

        if converted and cid is not None:
            _, _, tier = customer_meta[cid]
            oid = f"ORD-{order_seq:05d}"
            order_seq += 1
            item_count = rng.choices(
                [1, 2, 3, 4, 5], weights=[0.38, 0.30, 0.18, 0.09, 0.05], k=1
            )[0]
            unit_price = rng.uniform(28.0, 145.0) * tier_spend_mult[tier]
            gross = round(item_count * unit_price, 2)
            disc_rate = 0.0 if rng.random() < 0.45 else rng.choice([0.05, 0.10, 0.15, 0.20])
            discount = round(gross * disc_rate, 2)
            net = round(gross - discount, 2)
            status = rng.choices(
                ["completed", "refunded", "cancelled"],
                weights=[0.84, 0.10, 0.06],
                k=1,
            )[0]
            orders.append((oid, cid, camp_id, s_date, status, gross, discount, net, item_count))

    # Add direct repeat orders to reach a richer order table (~620 orders)
    while len(orders) < 620:
        if rng.random() < 0.36:
            o_date = _random_date_between(rng, date(2025, 10, 1), AS_OF_DATE)
        else:
            o_date = _random_date_between(rng, START_DATE, date(2025, 9, 30))
        eligible = [k for k, (su, _, _) in customer_meta.items() if su <= o_date]
        cid = rng.choice(eligible) if eligible else "CUST-0001"
        _, _, tier = customer_meta[cid]
        camp_id = pick_campaign(o_date, allow_null=True)
        oid = f"ORD-{order_seq:05d}"
        order_seq += 1
        item_count = rng.choices([1, 2, 3, 4, 5], weights=[0.35, 0.32, 0.18, 0.10, 0.05], k=1)[0]
        unit_price = rng.uniform(32.0, 160.0) * tier_spend_mult[tier]
        gross = round(item_count * unit_price, 2)
        disc_rate = 0.0 if rng.random() < 0.50 else rng.choice([0.05, 0.10, 0.15])
        discount = round(gross * disc_rate, 2)
        net = round(gross - discount, 2)
        status = rng.choices(
            ["completed", "refunded", "cancelled"],
            weights=[0.85, 0.09, 0.06],
            k=1,
        )[0]
        orders.append((oid, cid, camp_id, o_date, status, gross, discount, net, item_count))

    raw_pii_users = [
        (c[0], c[4], c[5], f"tok_{i:04d}") for i, c in enumerate(customers[:20], start=1)
    ]
    internal_secrets = [
        ("warehouse_api_key", "REDACTED_PLACEHOLDER"),
        ("billing_account", "ACCT-DEMO-000"),
    ]

    return {
        "dim_customers": customers,
        "dim_campaigns": campaigns,
        "fct_sessions": sessions,
        "fct_orders": orders,
        "raw_pii_users": raw_pii_users,
        "internal_secrets": internal_secrets,
    }


def _sql_literal(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, date):
        return f"DATE '{value.isoformat()}'"
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def _bulk_insert(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    rows: list[tuple],
    chunk_size: int = 250,
) -> None:
    if not rows:
        return
    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        values_sql = ",\n".join(
            "(" + ", ".join(_sql_literal(cell) for cell in row) + ")" for row in chunk
        )
        conn.execute(f"INSERT INTO {table_name} VALUES {values_sql}")


def seed_connection(conn: duckdb.DuckDBPyConnection, seed: int = SEED_VALUE) -> None:
    """Create and populate the star schema tables on an open DuckDB connection."""
    rows = build_synthetic_rows(seed=seed)

    conn.execute(
        """
        CREATE OR REPLACE TABLE dim_customers (
            customer_id VARCHAR PRIMARY KEY,
            signup_date DATE,
            region VARCHAR,
            tier VARCHAR,
            email VARCHAR,
            phone VARCHAR
        );
        CREATE OR REPLACE TABLE dim_campaigns (
            campaign_id VARCHAR PRIMARY KEY,
            campaign_name VARCHAR,
            channel VARCHAR,
            budget_usd DOUBLE,
            start_date DATE,
            end_date DATE
        );
        CREATE OR REPLACE TABLE fct_sessions (
            session_id VARCHAR PRIMARY KEY,
            customer_id VARCHAR,
            campaign_id VARCHAR,
            session_date DATE,
            device_type VARCHAR,
            converted BOOLEAN,
            session_duration_sec INTEGER
        );
        CREATE OR REPLACE TABLE fct_orders (
            order_id VARCHAR PRIMARY KEY,
            customer_id VARCHAR,
            campaign_id VARCHAR,
            order_date DATE,
            status VARCHAR,
            gross_revenue DOUBLE,
            discount_amount DOUBLE,
            net_revenue DOUBLE,
            item_count INTEGER
        );
        CREATE OR REPLACE TABLE raw_pii_users (
            customer_id VARCHAR PRIMARY KEY,
            email VARCHAR,
            phone VARCHAR,
            auth_token VARCHAR
        );
        CREATE OR REPLACE TABLE internal_secrets (
            secret_name VARCHAR PRIMARY KEY,
            secret_value VARCHAR
        );
        """
    )

    conn.execute("BEGIN TRANSACTION")
    try:
        _bulk_insert(conn, "dim_customers", rows["dim_customers"])
        _bulk_insert(conn, "dim_campaigns", rows["dim_campaigns"])
        _bulk_insert(conn, "fct_sessions", rows["fct_sessions"])
        _bulk_insert(conn, "fct_orders", rows["fct_orders"])
        _bulk_insert(conn, "raw_pii_users", rows["raw_pii_users"])
        _bulk_insert(conn, "internal_secrets", rows["internal_secrets"])
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def seed_duckdb(db_path: str | Path = "data/warehouse.duckdb", seed: int = SEED_VALUE) -> Path:
    """Create a deterministic DuckDB database file on disk."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(target)) as conn:
        seed_connection(conn, seed=seed)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic DuckDB e-commerce warehouse.")
    parser.add_argument("--path", default="data/warehouse.duckdb", help="Output DuckDB path.")
    parser.add_argument("--seed", type=int, default=SEED_VALUE, help="Random seed.")
    args = parser.parse_args()
    out = seed_duckdb(args.path, seed=args.seed)
    print(f"Seeded DuckDB warehouse at {out}")


if __name__ == "__main__":
    main()
