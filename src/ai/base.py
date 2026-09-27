"""Shared JSON-client protocol for Gemini and local OpenAI-compatible servers."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from collections.abc import Callable
from typing import Any, Protocol, Type, TypeVar

from pydantic import BaseModel, Field, ValidationError

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_OUTPUT_TOKENS = 2048

# Retry when providers throttle (429 / quota). Backoff stays within ~one minute.
DEFAULT_MAX_RETRIES = 3
DEFAULT_INITIAL_BACKOFF_SECONDS = 5.0
DEFAULT_MAX_BACKOFF_SECONDS = 60.0

logger = logging.getLogger(__name__)

T = TypeVar("T")


class JSONClient(Protocol):
    model: str

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        response_format: Type[BaseModel] | None = None,
    ) -> dict[str, Any]: ...


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    n_calls: int = 0
    model: str = ""


class UsageMeter:
    """Accumulate token usage for LLM jobs such as structure vs rewrite."""

    def __init__(self) -> None:
        self.by_job: dict[str, TokenUsage] = {}

    def add(self, usage: TokenUsage | None, *, job: str) -> None:
        if usage is None:
            return
        bucket = self.by_job.setdefault(job, TokenUsage(model=usage.model))
        bucket.prompt_tokens += usage.prompt_tokens
        bucket.completion_tokens += usage.completion_tokens
        added_total = usage.total_tokens or (
            usage.prompt_tokens + usage.completion_tokens
        )
        bucket.total_tokens += added_total
        bucket.n_calls += usage.n_calls or 1
        if usage.model:
            bucket.model = usage.model

    def job(self, name: str) -> dict[str, Any]:
        return self.by_job.get(name, TokenUsage()).model_dump()


def token_usage_from_openai_response(response: Any, *, model: str) -> TokenUsage:
    usage = getattr(response, "usage", None)
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
    completion = (
        int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
    )
    total = int(getattr(usage, "total_tokens", 0) or 0) if usage is not None else 0
    if not total:
        total = prompt + completion
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        n_calls=1,
        model=model,
    )


def token_usage_from_gemini_response(response: Any, *, model: str) -> TokenUsage:
    meta = getattr(response, "usage_metadata", None)
    prompt = (
        int(getattr(meta, "prompt_token_count", 0) or 0) if meta is not None else 0
    )
    completion = (
        int(getattr(meta, "candidates_token_count", 0) or 0) if meta is not None else 0
    )
    total = int(getattr(meta, "total_token_count", 0) or 0) if meta is not None else 0
    if not total:
        total = prompt + completion
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        n_calls=1,
        model=model,
    )


def load_ai_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass


class JsonParseResult(BaseModel):
    """Decoded model JSON plus whether parse and schema checks succeeded."""

    data: dict[str, Any] = Field(default_factory=dict)
    raw_text: str = ""
    parse_ok: bool = False
    parse_error: str = ""
    schema_ok: bool = True


def decode_json_object(text: str | None) -> JsonParseResult:
    """Parse a JSON object and keep the raw text plus a failure reason.

    Args:
        text (str | None): Model output, possibly fenced or empty.

    Returns:
        JsonParseResult: ``data`` is ``{}`` when parse fails; ``raw_text`` is
        always the original string so callers can retry with it.
    """
    raw_text = text or ""
    stripped = _FENCE.sub("", raw_text.strip()).strip()
    if not stripped:
        return JsonParseResult(
            data={},
            raw_text=raw_text,
            parse_ok=False,
            parse_error="empty",
        )
    try:
        loaded = json.loads(stripped)
    except json.JSONDecodeError:
        return JsonParseResult(
            data={},
            raw_text=raw_text,
            parse_ok=False,
            parse_error="json_decode",
        )
    if not isinstance(loaded, dict):
        return JsonParseResult(
            data={},
            raw_text=raw_text,
            parse_ok=False,
            parse_error="not_object",
        )
    return JsonParseResult(
        data=loaded,
        raw_text=raw_text,
        parse_ok=True,
    )


def parse_json_object(text: str | None) -> dict[str, Any]:
    return decode_json_object(text).data


def json_response_from_text(
    text: str | None,
    response_format: Type[BaseModel] | None = None,
) -> JsonParseResult:
    """Decode model JSON, then optionally validate against ``response_format``.

    Parse failure stays distinct from a well-formed empty object. Schema
    failure keeps the decoded dict and sets ``schema_ok`` False.

    Args:
        text (str | None): Raw model output.
        response_format (Type[BaseModel] | None): Optional Pydantic schema.

    Returns:
        JsonParseResult: Decoded ``data`` plus parse/schema flags and raw text.
    """
    parsed = decode_json_object(text)
    if not parsed.parse_ok or response_format is None:
        return parsed
    try:
        parsed.data = response_format.model_validate(parsed.data).model_dump(
            mode="json"
        )
        parsed.schema_ok = True
    except ValidationError:
        parsed.schema_ok = False
        parsed.parse_error = "schema_validation"
    return parsed


def coerce_to_response_format(
    data: dict[str, Any],
    response_format: Type[BaseModel] | None,
) -> dict[str, Any]:
    """Validate against a Pydantic model; on failure return the raw dict (soft fallback)."""
    if response_format is None or not data:
        return data
    try:
        return response_format.model_validate(data).model_dump(mode="json")
    except ValidationError:
        return data


def env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def is_rate_limit_error(exc: BaseException) -> bool:
    """True for HTTP 429 / quota / ResourceExhausted style provider errors."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if status in (429, "429"):
        return True

    name = type(exc).__name__.lower()
    if "ratelimit" in name or "resourceexhausted" in name:
        return True

    message = str(exc).lower()
    markers = (
        "429",
        "rate limit",
        "rate_limit",
        "resource exhausted",
        "quota exceeded",
        "too many requests",
        "exceeded your current quota",
    )
    return any(marker in message for marker in markers)


def call_with_rate_limit_retry(
    operation: Callable[[], T],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    initial_backoff_seconds: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
) -> T:
    """Run ``operation``, retrying on rate-limit errors with exponential backoff.

    Args:
        operation: Zero-arg callable that performs the API request.
        max_retries: Extra attempts after the first failure (not counting the first try).
        initial_backoff_seconds: Sleep before the first retry.
        max_backoff_seconds: Cap on sleep so waits stay roughly within one minute.

    Returns:
        The return value of ``operation`` on success.

    Raises:
        Exception: Re-raises the last error if it is not rate-limited, or if retries
        are exhausted.
    """
    attempt = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            if not is_rate_limit_error(exc) or attempt >= max_retries:
                raise
            delay = min(
                max_backoff_seconds,
                initial_backoff_seconds * (2**attempt),
            )
            # Light jitter to avoid synchronized retries across workers.
            delay *= 0.8 + 0.4 * random.random()
            logger.warning(
                "Rate limited (attempt %d/%d); sleeping %.1fs: %s",
                attempt + 1,
                max_retries,
                delay,
                exc,
            )
            time.sleep(delay)
            attempt += 1
