"""OpenAI-compatible JSON client (LM Studio, local vLLM, etc.)."""

from __future__ import annotations

from typing import Any

from src.ai.base import env_first, load_ai_env, parse_json_object

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_MODEL = "local-model"
DEFAULT_TEMPERATURE = 1.0

class LocalJSONClient:
    """Call a local OpenAI-compatible endpoint and parse JSON."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "Install openai to use a local endpoint (pip install openai)."
            ) from exc

        load_ai_env()
        self.base_url = (
            base_url
            or env_first("OPENAI_BASE_URL", "LOCAL_BASE_URL")
            or DEFAULT_BASE_URL
        )
        self.api_key = (
            api_key
            or env_first("OPENAI_API_KEY", "LOCAL_API_KEY")
            or "lm-studio"
        )
        self.model = (
            model
            or env_first("LOCAL_MODEL", "OPENAI_MODEL")
            or DEFAULT_MODEL
        )
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        try:
            response = self._client.chat.completions.create(
                **kwargs,
                response_format={"type": "json_object"},
            )
        except Exception:
            response = self._client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        return parse_json_object(content)
