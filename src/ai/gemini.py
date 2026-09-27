"""Gemini JSON client (google-genai SDK)."""

from __future__ import annotations

from typing import Any, Type

from pydantic import BaseModel

from src.ai.base import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    TokenUsage,
    call_with_rate_limit_retry,
    env_first,
    json_response_from_text,
    load_ai_env,
    token_usage_from_gemini_response,
)

DEFAULT_MODEL = "gemini-3.1-flash-lite"

def get_gemini_schema(model: type) -> dict:
    """Generates a JSON schema from a Pydantic model and strips additionalProperties."""
    def remove_additional_props(d):
        if isinstance(d, dict):
            d.pop("additionalProperties", None)
            d.pop("additional_properties", None)
            for v in d.values():
                remove_additional_props(v)
        elif isinstance(d, list):
            for item in d:
                remove_additional_props(item)
    
    # Export raw schema dictionary from Pydantic
    schema = model.model_json_schema()
    remove_additional_props(schema)
    return schema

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
        self.last_raw_text = ""
        self.last_parse_ok = False
        self.last_parse_error = ""
        self.last_schema_ok = True

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        response_format: Type[BaseModel] | None = None,
    ) -> dict[str, Any]:
        from google.genai import types

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
        }
        if response_format is not None:
            config_kwargs["response_schema"] = get_gemini_schema(response_format)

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
        try:
            content = response.text
        except Exception:
            content = ""
        parsed = json_response_from_text(content, response_format)
        self.last_raw_text = parsed.raw_text
        self.last_parse_ok = parsed.parse_ok
        self.last_parse_error = parsed.parse_error
        self.last_schema_ok = parsed.schema_ok
        return parsed.data
