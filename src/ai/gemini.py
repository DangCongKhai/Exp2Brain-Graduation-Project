"""Gemini JSON client (google-genai SDK)."""

from __future__ import annotations

from typing import Any, Type

from pydantic import BaseModel

from src.ai.base import (
    DEFAULT_TEMPERATURE,
    TokenUsage,
    call_with_rate_limit_retry,
    coerce_to_response_format,
    env_first,
    load_ai_env,
    parse_json_object,
    token_usage_from_gemini_response,
)

DEFAULT_MODEL = "gemini-3.1-flash-lite"


class GeminiJSONClient:
    """Call Gemini and parse a JSON object from the response."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "Install google-genai to use Gemini (pip install google-genai)."
            ) from exc

        load_ai_env()
        key = api_key or env_first("GEMINI_API_KEY", "GOOGLE_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) for Gemini.")
        self.model = model or env_first("GEMINI_MODEL") or DEFAULT_MODEL
        self._client = genai.Client(api_key=key)
        self.last_usage = TokenUsage(model=self.model)

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
        response_format: Type[BaseModel] | None = None,
    ) -> dict[str, Any]:
        from google.genai import types

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "response_mime_type": "application/json",
        }
        if response_format is not None:
            config_kwargs["response_schema"] = response_format

        def _request() -> Any:
            return self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )

        response = call_with_rate_limit_retry(_request)
        self.last_usage = token_usage_from_gemini_response(
            response, model=self.model
        )
        data = parse_json_object(response.text)
        return coerce_to_response_format(data, response_format)
