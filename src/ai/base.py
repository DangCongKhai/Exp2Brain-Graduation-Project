"""Shared JSON-client protocol for Gemini and local OpenAI-compatible servers."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


class JSONClient(Protocol):
    model: str

    def generate_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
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


def env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default
