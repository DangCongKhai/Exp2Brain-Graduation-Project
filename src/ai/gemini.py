"""Gemini JSON client (google-genai SDK)."""

from __future__ import annotations

from typing import Any

from src.ai.base import env_first, load_ai_env, parse_json_object

DEFAULT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_TEMPERATURE = 1.0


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

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> dict[str, Any]:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
        return parse_json_object(response.text)
