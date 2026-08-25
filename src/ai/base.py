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

from pydantic import BaseModel, ValidationError

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
DEFAULT_TEMPERATURE = 1.0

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
        response_format: Type[BaseModel] | None = None,
    ) -> dict[str, Any]: ...


def load_ai_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass


def parse_json_object(text: str | None) -> dict[str, Any]:
    raw = _FENCE.sub("", (text or "").strip()).strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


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
