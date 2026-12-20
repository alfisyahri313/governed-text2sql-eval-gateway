"""Protocol and normalized output for Text-to-SQL generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class GenerationResult:
    """Output of an LLM Text-to-SQL generation step."""

    action: Literal["sql", "clarify"]
    sql: str | None = None
    clarification_prompt: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model: str = "unknown"
    provider: str = "unknown"


class SQLGenerator(Protocol):
    """Pluggable LLM provider interface."""

    name: str
    model: str

    def generate(
        self,
        *,
        question: str,
        semantic_context: str,
        dialect: str,
    ) -> GenerationResult:
        """Translate a natural-language question into SQL or a clarification prompt."""
