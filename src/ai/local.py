"""OpenAI-compatible JSON client (LM Studio, local vLLM, etc.)."""

from __future__ import annotations

from typing import Any, Type

from pydantic import BaseModel

from src.ai.base import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    TokenUsage,
    call_with_rate_limit_retry,
    env_first,
    is_rate_limit_error,
    json_response_from_text,
    load_ai_env,
    token_usage_from_openai_response,
)

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_MODEL = "qwen/qwen3.5-9b"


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
        # Some environments have an `openai` version that is not compatible
        # with the installed `httpx` (e.g. `httpx.Client(proxies=...)` kwarg).
        # We defer failure to `generate_json()` so lightweight uses like
        # `isinstance(get_rewriter("locally"), ...)` do not crash.
        try:
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
            self._client_init_error: Exception | None = None
        except TypeError as exc:
            self._client = None
            self._client_init_error = exc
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
        if self._client is None:
            raise RuntimeError(
                "LocalJSONClient could not be initialized. "
                "The installed `openai` / `httpx` versions appear incompatible. "
                "Original error: "
                + str(self._client_init_error)
            )

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "extra_body" : {"chat_template_kwargs": {
                    "enable_thinking": False
                }
            }
        }

        format_candidates: list[dict[str, Any] | None] = []
        if response_format is not None:
            format_candidates.append(
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_format.__name__,
                        "schema": response_format.model_json_schema(),
                    },
                }
            )
        format_candidates.append({"type": "json_object"})
        format_candidates.append(None)

        response = None
        last_error: Exception | None = None
        for openai_response_format in format_candidates:
            try:
                call_kwargs = dict(kwargs)
                if openai_response_format is not None:
                    call_kwargs["response_format"] = openai_response_format

                def _request(
                    request_kwargs: dict[str, Any] = call_kwargs,
                ) -> Any:
                    return self._client.chat.completions.create(**request_kwargs)

                response = call_with_rate_limit_retry(_request)
                break
            except Exception as exc:
                # Exhausted rate-limit retries → fail closed; other errors try
                # the next response_format fallback.
                if is_rate_limit_error(exc):
                    raise
                last_error = exc
                continue
        if response is None:
            raise RuntimeError(
                f"Local JSON client failed after format fallbacks: {last_error}"
            )

        content = response.choices[0].message.content
        self.last_usage = token_usage_from_openai_response(
            response, model=self.model
        )
        parsed = json_response_from_text(content, response_format)
        self.last_raw_text = parsed.raw_text
        self.last_parse_ok = parsed.parse_ok
        self.last_parse_error = parsed.parse_error
        self.last_schema_ok = parsed.schema_ok
        return parsed.data
