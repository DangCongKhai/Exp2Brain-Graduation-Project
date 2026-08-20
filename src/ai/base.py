"""Shared JSON-client protocol for Gemini and local OpenAI-compatible servers."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol, Type

from pydantic import BaseModel, ValidationError

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
DEFAULT_TEMPERATURE = 1.0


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
