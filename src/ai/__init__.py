"""JSON clients for rewrite and table-structure extraction."""

from __future__ import annotations

from src.ai.base import JSONClient
from src.ai.gemini import GeminiJSONClient
from src.ai.local import LocalJSONClient

_PROVIDERS = {
    "gemini": "gemini",
    "locally": "locally",
    "local": "locally",
    "openai": "locally",
}


def get_json_client(
    provider: str = "gemini",
    **kwargs,
) -> JSONClient:
    """Return a JSON client: `gemini` or `locally` (LM Studio / OpenAI-compatible).

    `openai` and `local` are aliases for `locally`.
    """
    mapped = _PROVIDERS.get(provider)
    if mapped is None:
        raise ValueError(
            f"Unknown AI provider {provider!r}. Use 'gemini' or 'locally'."
        )
    if mapped == "gemini":
        return GeminiJSONClient(**kwargs)
    return LocalJSONClient(**kwargs)


def get_gemini_client(**kwargs) -> GeminiJSONClient:
    return GeminiJSONClient(**kwargs)


__all__ = [
    "JSONClient",
    "GeminiJSONClient",
    "LocalJSONClient",
    "get_json_client",
    "get_gemini_client",
]
