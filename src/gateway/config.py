"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database backend
    db_backend: Literal["duckdb", "bigquery"] = "duckdb"
    duckdb_path: str = "data/warehouse.duckdb"

    # Optional BigQuery target
    bigquery_project: str | None = None
    bigquery_dataset: str = "analytics"
    bigquery_location: str = "US"
    bigquery_max_bytes_billed: int = Field(default=50_000_000, gt=0)

    # LLM provider
    llm_provider: Literal["mock", "gemini", "openai"] = "mock"
    llm_model: str | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    llm_timeout_seconds: float = Field(default=20.0, gt=0)

    # Estimated token pricing (USD per 1M tokens)
    llm_input_cost_per_1m_usd: float = Field(default=0.15, ge=0.0)
    llm_output_cost_per_1m_usd: float = Field(default=0.60, ge=0.0)

    # Governance, rate limiting, caching, observability
    semantic_layer_path: str = "semantic/metrics.yml"
    rate_limit_requests: int = Field(default=30, gt=0)
    rate_limit_window_seconds: int = Field(default=60, gt=0)
    cache_ttl_seconds: int = Field(default=300, ge=0)
    cache_max_entries: int = Field(default=256, gt=0)
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
