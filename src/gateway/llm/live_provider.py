"""Pluggable live LLM adapters (Gemini / OpenAI) configured strictly via env vars."""

from __future__ import annotations

import json
import os

import httpx

from gateway.llm.base import GenerationResult, SQLGenerator

SYSTEM_INSTRUCTIONS = """You are an enterprise analytics Text-to-SQL assistant.
Respond ONLY with a valid JSON object matching one of these two shapes:
1. {"action": "sql", "sql": "<single read-only SQL query>"}
2. {"action": "clarify", "clarification_prompt": "<short question asking the user to clarify>"}

Rules:
- Never emit DDL, DML, or multiple statements.
- Use only approved tables, columns, and joins from the semantic context.
- Never use SELECT *.
- If the request is ambiguous (missing metric, timeframe, or entity), return action="clarify".
- Do not wrap the JSON in extra prose."""


def _parse_json_response(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Fallback: treat raw text as SQL only if JSON decoding failed
    return {"action": "sql", "sql": cleaned}


def _calc_cost(
    prompt_tokens: int,
    completion_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    return round(
        (prompt_tokens / 1_000_000) * input_cost_per_1m
        + (completion_tokens / 1_000_000) * output_cost_per_1m,
        6,
    )


class GeminiSQLGenerator:
    """Google Gemini REST adapter (reads GEMINI_API_KEY from environment)."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.0-flash",
        timeout_seconds: float = 20.0,
        input_cost_per_1m_usd: float = 0.15,
        output_cost_per_1m_usd: float = 0.60,
    ) -> None:
        resolved = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        self._api_key = resolved
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd

    def generate(
        self,
        *,
        question: str,
        semantic_context: str,
        dialect: str,
    ) -> GenerationResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        prompt = (
            f"{SYSTEM_INSTRUCTIONS}\n\n"
            f"Semantic layer ({dialect}):\n{semantic_context}\n\n"
            f"User question: {question}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, params={"key": self._api_key}, json=body)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates") or []
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                text = str(parts[0].get("text", ""))
        usage = data.get("usageMetadata") or {}
        p_tokens = int(usage.get("promptTokenCount", 0))
        c_tokens = int(usage.get("candidatesTokenCount", 0))
        parsed = _parse_json_response(text)
        action = "clarify" if parsed.get("action") == "clarify" else "sql"
        return GenerationResult(
            action=action,
            sql=parsed.get("sql") if action == "sql" else None,
            clarification_prompt=parsed.get("clarification_prompt")
            if action == "clarify"
            else None,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            estimated_cost_usd=_calc_cost(
                p_tokens, c_tokens, self.input_cost_per_1m_usd, self.output_cost_per_1m_usd
            ),
            model=self.model,
            provider=self.name,
        )


class OpenAISQLGenerator:
    """OpenAI Chat Completions REST adapter (reads OPENAI_API_KEY from environment)."""

    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 20.0,
        input_cost_per_1m_usd: float = 0.15,
        output_cost_per_1m_usd: float = 0.60,
    ) -> None:
        resolved = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        self._api_key = resolved
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd

    def generate(
        self,
        *,
        question: str,
        semantic_context: str,
        dialect: str,
    ) -> GenerationResult:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": (
                        f"Semantic layer ({dialect}):\n{semantic_context}\n\n"
                        f"User question: {question}"
                    ),
                },
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        text = str(choices[0]["message"]["content"]) if choices else ""
        usage = data.get("usage") or {}
        p_tokens = int(usage.get("prompt_tokens", 0))
        c_tokens = int(usage.get("completion_tokens", 0))
        parsed = _parse_json_response(text)
        action = "clarify" if parsed.get("action") == "clarify" else "sql"
        return GenerationResult(
            action=action,
            sql=parsed.get("sql") if action == "sql" else None,
            clarification_prompt=parsed.get("clarification_prompt")
            if action == "clarify"
            else None,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            estimated_cost_usd=_calc_cost(
                p_tokens, c_tokens, self.input_cost_per_1m_usd, self.output_cost_per_1m_usd
            ),
            model=self.model,
            provider=self.name,
        )


def build_live_provider(
    provider: str,
    *,
    model: str | None = None,
    gemini_api_key: str | None = None,
    openai_api_key: str | None = None,
    timeout_seconds: float = 20.0,
    input_cost_per_1m_usd: float = 0.15,
    output_cost_per_1m_usd: float = 0.60,
) -> SQLGenerator:
    """Instantiate a configured live LLM provider."""
    if provider == "gemini":
        return GeminiSQLGenerator(
            api_key=gemini_api_key,
            model=model or "gemini-2.0-flash",
            timeout_seconds=timeout_seconds,
            input_cost_per_1m_usd=input_cost_per_1m_usd,
            output_cost_per_1m_usd=output_cost_per_1m_usd,
        )
    if provider == "openai":
        return OpenAISQLGenerator(
            api_key=openai_api_key,
            model=model or "gpt-4o-mini",
            timeout_seconds=timeout_seconds,
            input_cost_per_1m_usd=input_cost_per_1m_usd,
            output_cost_per_1m_usd=output_cost_per_1m_usd,
        )
    raise ValueError(f"Unsupported live LLM provider: {provider}")
