"""Coordinate space: pubget CSV, table/methods regex, then paper-level LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from src.ai.base import JSONClient, UsageMeter
from src.schemas import CoordinateSpaceLLMResponse
from src.tables.coords import detect_coordinate_space

logger = logging.getLogger(__name__)

_VALID_SPACES = {"MNI", "Talairach", "unknown"}
_KNOWN_SPACES = {"MNI", "Talairach"}

_SYSTEM_PROMPT = """\
You extract the brain coordinate space used in an fMRI paper.
Return JSON only. No markdown fences or commentary.
"""

_INSTRUCTIONS = """\
Read the methods excerpt (fMRI, image acquisition, data analysis).
Return which atlas this paper's peak coordinates use.

Return JSON: {"coordinate_space": "MNI" | "Talairach" | "unknown"}

Rules:
- MNI if the text names MNI, MNI152, or Montreal Neurological Institute.
- Talairach if the text names Talairach or Talairach-Tournoux.
- unknown if the space is not stated or is ambiguous.
Do not guess from coordinate magnitudes. Do not invent a space.
"""


def normalize_coordinate_space(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text == "mni":
        return "MNI"
    if text in {"talairach", "tal"}:
        return "Talairach"
    return "unknown"


def load_pubget_coordinate_spaces(path: Path | str) -> dict[int, str]:
    """Load PMCID → MNI/Talairach from pubget coordinate_space.csv.

    Args:
        path (Path | str): CSV with columns pmcid, coordinate_space.

    Returns:
        dict[int, str]: Known spaces only; UNKNOWN rows are omitted.
    """
    csv_path = Path(path)
    mapping: dict[int, str] = {}
    if not csv_path.exists():
        logger.warning("Pubget coordinate_space CSV not found: %s", csv_path)
        return mapping
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                pmcid = int(str(row.get("pmcid") or "").strip())
            except (TypeError, ValueError):
                continue
            space = normalize_coordinate_space(row.get("coordinate_space"))
            if space in _KNOWN_SPACES:
                mapping[pmcid] = space
    return mapping


def extract_coordinate_space(
    *,
    methods_excerpt: str = "",
    client: JSONClient,
    usage_meter: UsageMeter | None = None,
) -> str:
    """Ask the LLM for MNI vs Talairach from paper methods.

    Args:
        methods_excerpt (str): Methods / fMRI / analysis text.
        client (JSONClient): Gemini or local OpenAI-compatible JSON client.
        usage_meter (UsageMeter | None): Optional accumulator for this HTTP call.

    Returns:
        str: ``MNI``, ``Talairach``, or ``unknown``.
    """
    payload = {
        "methods_excerpt": methods_excerpt or "",
        "instructions": _INSTRUCTIONS,
    }
    try:
        data = client.generate_json(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=json.dumps(payload),
            response_format=CoordinateSpaceLLMResponse,
        )
    except Exception:
        logger.exception("LLM coordinate-space call failed")
        return "unknown"
    if usage_meter is not None:
        usage_meter.add(getattr(client, "last_usage", None), job="coord_space")
    if not isinstance(data, dict):
        return "unknown"
    space = normalize_coordinate_space(data.get("coordinate_space"))
    return space if space in _VALID_SPACES else "unknown"


def resolve_coordinate_space(
    *,
    caption: str | None = None,
    table_notes: str = "",
    table_label: str | None = None,
    headers: list[str] | None = None,
    methods_excerpt: str = "",
    csv_space: str | None = None,
    client: JSONClient | None = None,
    usage_meter: UsageMeter | None = None,
) -> str:
    """CSV, table regex, methods regex, then methods LLM if still unknown.

    Dual MNI+Talairach mentions in any regex stage stay ``unknown`` so the
    LLM can disambiguate (option A).

    Args:
        caption (str | None): Table caption text.
        table_notes (str): Table footnote / legend text.
        table_label (str | None): Optional table label.
        headers (list[str] | None): Flattened header cells.
        methods_excerpt (str): Paper methods text for regex then LLM fallback.
        csv_space (str | None): Pubget article-level space, if known.
        client (JSONClient | None): Optional LLM client for unknown regex hits.
        usage_meter (UsageMeter | None): Optional accumulator for the LLM call.

    Returns:
        str: ``MNI``, ``Talairach``, or ``unknown``.
    """
    csv_normalized = normalize_coordinate_space(csv_space)
    if csv_normalized in _KNOWN_SPACES:
        return csv_normalized
    space = detect_coordinate_space(
        caption, table_notes, table_label, " ".join(headers or [])
    )
    if space in _KNOWN_SPACES:
        return space
    methods_text = (methods_excerpt or "").strip()
    if methods_text:
        space = detect_coordinate_space(methods_text)
        if space in _KNOWN_SPACES:
            return space
    if client is None or not methods_text:
        return "unknown"
    return extract_coordinate_space(
        methods_excerpt=methods_excerpt,
        client=client,
        usage_meter=usage_meter,
    )


def coord_space_cache_key(pmid: int) -> str:
    return str(int(pmid))


def coord_space_cache_fingerprint(*, model: str) -> str:
    schema_fields = ",".join(CoordinateSpaceLLMResponse.model_fields.keys())
    payload = "\n".join(
        [_SYSTEM_PROMPT, _INSTRUCTIONS, model, schema_fields]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CoordSpaceCache:
    tables: dict[str, str] = field(default_factory=dict)


def load_coord_space_cache(
    path: Path | str,
    *,
    fingerprint: str,
) -> CoordSpaceCache:
    cache_path = Path(path)
    if not cache_path.exists():
        return CoordSpaceCache()
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning(
            "Could not read LLM coord-space cache %s; starting empty", cache_path
        )
        return CoordSpaceCache()
    if not isinstance(payload, dict):
        return CoordSpaceCache()
    if payload.get("fingerprint") != fingerprint:
        logger.info(
            "LLM coord-space cache fingerprint mismatch (%s); ignoring stale cache",
            cache_path,
        )
        return CoordSpaceCache()
    tables = payload.get("tables") or {}
    if not isinstance(tables, dict):
        tables = {}
    cleaned: dict[str, str] = {}
    for key, value in tables.items():
        space = normalize_coordinate_space(value)
        if space in _VALID_SPACES:
            cleaned[str(key)] = space
    return CoordSpaceCache(tables=cleaned)


def save_coord_space_cache(
    path: Path | str,
    *,
    fingerprint: str,
    model: str,
    tables: dict[str, str],
) -> Path:
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": fingerprint,
        "model": model,
        "tables": tables,
    }
    cache_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return cache_path
