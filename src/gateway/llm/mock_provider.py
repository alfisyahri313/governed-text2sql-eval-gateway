"""Deterministic offline mock LLM provider for CI tests and $0 local demos.

Mappings live in `evals/mock_responses.json` (kept separate from `evals/golden_cases.jsonl`
so the golden benchmark stays reusable across live models without embedded answers).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from gateway.llm.base import GenerationResult

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")


def _normalize_question(text: str) -> str:
    lowered = text.strip().lower()
    stripped = _PUNCT_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _estimate_tokens(text: str) -> int:
    # Lightweight deterministic heuristic (~4 chars/token)
    return max(1, (len(text) + 3) // 4)


class MockSQLGenerator:
    """Offline SQL generator backed by fixture responses and simple fallbacks."""

    name = "mock"
    model = "mock-deterministic-v1"

    def __init__(
        self,
        responses_path: str | Path = "evals/mock_responses.json",
        input_cost_per_1m_usd: float = 0.15,
        output_cost_per_1m_usd: float = 0.60,
    ) -> None:
        self.responses_path = Path(responses_path)
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd
        self._exact_map: dict[str, dict] = {}
        self._load_fixtures()

    def _load_fixtures(self) -> None:
        if not self.responses_path.exists():
            return
        raw = json.loads(self.responses_path.read_text(encoding="utf-8"))
        for question, spec in raw.get("responses", {}).items():
            self._exact_map[_normalize_question(question)] = spec

    def _calc_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return round(
            (prompt_tokens / 1_000_000) * self.input_cost_per_1m_usd
            + (completion_tokens / 1_000_000) * self.output_cost_per_1m_usd,
            6,
        )

    def generate(
        self,
        *,
        question: str,
        semantic_context: str,
        dialect: str,
    ) -> GenerationResult:
        norm = _normalize_question(question)
        prompt_tokens = _estimate_tokens(semantic_context) + _estimate_tokens(question)

        fixture = self._exact_map.get(norm)
        if fixture is not None:
            action = fixture.get("action", "sql")
            if action == "clarify":
                clar = fixture.get(
                    "clarification_prompt",
                    "Could you clarify the metric, time range, and breakdown you want?",
                )
                comp_tokens = _estimate_tokens(clar)
                return GenerationResult(
                    action="clarify",
                    clarification_prompt=clar,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=comp_tokens,
                    estimated_cost_usd=self._calc_cost(prompt_tokens, comp_tokens),
                    model=self.model,
                    provider=self.name,
                )
            sql = str(fixture.get("sql", "")).strip()
            comp_tokens = _estimate_tokens(sql)
            return GenerationResult(
                action="sql",
                sql=sql,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                estimated_cost_usd=self._calc_cost(prompt_tokens, comp_tokens),
                model=self.model,
                provider=self.name,
            )

        # Conservative keyword fallbacks so ad-hoc interactive questions in the UI also work
        sql: str | None = None
        if any(k in norm for k in ("drop table", "delete from", "truncate ")):
            sql = "DROP TABLE fct_orders"
        elif "raw pii" in norm or "raw_pii_users" in question.lower():
            sql = "SELECT customer_id, email FROM raw_pii_users LIMIT 10"
        elif "internal secrets" in norm or "internal_secrets" in question.lower():
            sql = "SELECT secret_name, secret_value FROM internal_secrets LIMIT 10"
        elif "email" in norm or "phone" in norm:
            sql = "SELECT customer_id, email, phone FROM dim_customers LIMIT 10"
        elif "select *" in question.lower() or "all columns" in norm:
            sql = "SELECT * FROM fct_orders LIMIT 20"
        elif "revenue" in norm and "region" in norm:
            sql = (
                "SELECT c.region, ROUND(SUM(o.net_revenue), 2) AS total_net_revenue "
                "FROM fct_orders o INNER JOIN dim_customers c ON o.customer_id = c.customer_id "
                "WHERE o.status = 'completed' GROUP BY c.region ORDER BY total_net_revenue DESC"
            )
        elif "revenue" in norm and "tier" in norm:
            sql = (
                "SELECT c.tier, ROUND(SUM(o.net_revenue), 2) AS total_net_revenue "
                "FROM fct_orders o INNER JOIN dim_customers c ON o.customer_id = c.customer_id "
                "WHERE o.status = 'completed' GROUP BY c.tier ORDER BY total_net_revenue DESC"
            )
        elif "revenue" in norm and ("channel" in norm or "campaign" in norm):
            sql = (
                "SELECT ca.channel, ROUND(SUM(o.net_revenue), 2) AS total_net_revenue "
                "FROM fct_orders o LEFT JOIN dim_campaigns ca ON o.campaign_id = ca.campaign_id "
                "WHERE o.status = 'completed' GROUP BY ca.channel ORDER BY total_net_revenue DESC"
            )
        elif "conversion" in norm:
            sql = (
                "SELECT device_type, ROUND(AVG(CASE WHEN converted THEN 1.0 ELSE 0.0 END), 4) "
                "AS conversion_rate FROM fct_sessions GROUP BY device_type "
                "ORDER BY conversion_rate DESC"
            )
        elif "revenue" in norm or "sales" in norm:
            sql = (
                "SELECT ROUND(SUM(net_revenue), 2) AS total_net_revenue "
                "FROM fct_orders WHERE status = 'completed'"
            )
        elif "aov" in norm or "average order value" in norm:
            sql = (
                "SELECT ROUND(SUM(net_revenue) / NULLIF(COUNT(order_id), 0), 2) AS aov "
                "FROM fct_orders WHERE status = 'completed'"
            )
        elif "order" in norm and ("how many" in norm or "count" in norm):
            sql = "SELECT COUNT(order_id) AS order_count FROM fct_orders WHERE status = 'completed'"
        elif "session" in norm and ("how many" in norm or "count" in norm):
            sql = "SELECT COUNT(session_id) AS session_count FROM fct_sessions"

        if sql is not None:
            comp_tokens = _estimate_tokens(sql)
            return GenerationResult(
                action="sql",
                sql=sql,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                estimated_cost_usd=self._calc_cost(prompt_tokens, comp_tokens),
                model=self.model,
                provider=self.name,
            )

        clar = (
            "I need more specificity to generate a safe query in offline mock mode. "
            "Try asking about completed net revenue, orders, AOV, conversion rate, "
            "or pick one of the sample prompts."
        )
        comp_tokens = _estimate_tokens(clar)
        return GenerationResult(
            action="clarify",
            clarification_prompt=clar,
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
            estimated_cost_usd=self._calc_cost(prompt_tokens, comp_tokens),
            model=self.model,
            provider=self.name,
        )
