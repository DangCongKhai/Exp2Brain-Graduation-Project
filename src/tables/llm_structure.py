"""LLM table-structure assist: plan only, never invent coordinates."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from lxml import etree

from src.ai.base import JSONClient
from src.schemas import (
    TableMode,
    TableSectionHint,
    TableSectionRole,
    TableStructureHint,
    TableStructureLLMResponse,
)
from src.tables.classify import (
    cell_text,
    expand_tbody_grid,
    get_headers,
    infer_n_cols,
    is_note_banner_row,
    is_section_row,
    looks_like_abbreviation_section,
    looks_like_note_section,
)
from src.tables.coords import extract_all_xyz_from_cells, find_xyz_column_groups

logger = logging.getLogger(__name__)

_VALID_MODES = {m.value for m in TableMode}

_BAD_COMPARISON_HEADER = re.compile(
    r"(?i)\b(region|hemisphere|area|ba|brodmann|voxel|voxels|"
    r"coordinate|[xyz]|p-?value|t-?value|z-?value|cluster|size)\b"
)

_SYSTEM_PROMPT = (
    "You are an expert in extracting the LAYOUT of an fMRI peak-coordinate table. "
    "Do not invent x,y,z numbers. Return JSON only."
)

_INSTRUCTIONS = """\
Infer table layout from this preview.

Mode (pick exactly one):
- contrast_spans_col: contrast identity is a FULL-WIDTH BANNER row (large colspan). \
comparison_col must be null. Peer banners (e.g. "depressed > controls" then \
"regression PHQ-9") are BOTH outer — this is NOT two_level.
- contrast_spans_row: contrast lives in ONE body column, carried by rowspan or \
empty cells (e.g. a "Contrast" / "Comparison" column). Not Region/Hemisphere.
- two_level: ONLY when there is a real nested inner label under an outer group \
(e.g. "Controls > ASD" then "Dev > Sta", or "(i)" subsections). Two peer banners \
are contrast_spans_col, not two_level.
- headers_contrast: leaf identity comes from header parents of each xyz group.
- single_contrast: whole table is one contrast; no banners, no contrast column.

comparison_col: 0-based body column with contrast labels, or null.
NEVER Region, Hemisphere, BA, anatomy, or X/Y/Z. Anatomy rowspan is not a contrast column.

xyz_groups: list of [x_col, y_col, z_col] (0-based). Prefer MNI/Talairach/coordinates. \
Include every distinct xyz triplet (e.g. both hands).

section_rows: {row, role, label} for full-width banners that HAVE peak rows under them.
- outer: a contrast/condition banner with xyz rows before the next banner
- inner: nested contrast under the current outer (two_level only)
- alias: short parenthetical of the PREVIOUS banner only, e.g. "(SF-W>AF-W)"
Do NOT emit:
- "None" / n.s. / n/a / "no activations" / blank spacer rows (these are not labels)
- a contrast banner that has no x,y,z rows under it
- note rows

Return JSON matching keys: mode, comparison_col, xyz_groups, section_rows.
section_rows items: {row (int), role (outer|inner|alias|note), label (string)}.
"""


def compact_table_preview(
    table_element: etree._Element,
    *,
    caption: str | None = None,
    max_rows: int = 40,
) -> str:
    """Plain-text preview of headers + body for the structure model."""
    headers = get_headers(table_element)
    n_cols = infer_n_cols(table_element, headers)
    lines = [f"n_cols={n_cols}", f"caption={caption or ''}"]
    lines.append(
        "headers: " + " | ".join(f"[{i}] {h}" for i, h in enumerate(headers))
    )
    tbody = table_element.find(".//tbody")
    if tbody is None:
        return "\n".join(lines)
    for row_index, table_row in enumerate(tbody.findall("./tr")[:max_rows]):
        cells = []
        for cell in table_row.xpath("./td|./th"):
            colspan = cell.get("colspan") or "1"
            rowspan = cell.get("rowspan") or "1"
            text = cell_text(cell)[:80]
            flag = ""
            if colspan != "1":
                flag += f" cs={colspan}"
            if rowspan != "1":
                flag += f" rs={rowspan}"
            cells.append(f"{text}{flag}")
        lines.append(f"r{row_index}: " + " || ".join(cells))
    return "\n".join(lines)


def _clean_section_rows(raw_rows: list[Any]) -> list[TableSectionHint]:
    section_rows: list[TableSectionHint] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        try:
            row_index = int(row.get("row"))
            role = TableSectionRole(str(row.get("role")))
        except (TypeError, ValueError, KeyError):
            continue
        label = str(row.get("label") or "")
        if role == TableSectionRole.NOTE or looks_like_note_section(label):
            continue
        if not label.strip():
            continue
        if role == TableSectionRole.ALIAS and not looks_like_abbreviation_section(
            label
        ):
            role = TableSectionRole.OUTER
        elif role != TableSectionRole.ALIAS and looks_like_abbreviation_section(label):
            role = TableSectionRole.ALIAS
        section_rows.append(TableSectionHint(row=row_index, role=role, label=label))
    return section_rows


def hint_from_llm_json(data: dict[str, Any]) -> TableStructureHint | None:
    """Convert raw LLM JSON into a ``TableStructureHint`` (soft / partial parse).

    Args:
        data (dict[str, Any]): Parsed JSON object from the structure model.

    Returns:
        TableStructureHint | None: Hint with ``source=\"llm\"``, or None if empty/unusable.
    """
    if not data:
        return None
    mode = None
    raw_mode = data.get("mode")
    if isinstance(raw_mode, str) and raw_mode in _VALID_MODES:
        mode = TableMode(raw_mode)

    comparison_col = None
    has_comparison_col = "comparison_col" in data
    if has_comparison_col and data.get("comparison_col") is not None:
        try:
            comparison_col = int(data.get("comparison_col"))
        except (TypeError, ValueError):
            comparison_col = None
            has_comparison_col = False

    xyz_groups: list[tuple[int, int, int]] = []
    for group in data.get("xyz_groups") or []:
        if isinstance(group, (list, tuple)) and len(group) == 3:
            try:
                xyz_groups.append((int(group[0]), int(group[1]), int(group[2])))
            except (TypeError, ValueError):
                continue

    section_rows = _clean_section_rows(data.get("section_rows") or [])

    if (
        mode is None
        and not has_comparison_col
        and not xyz_groups
        and not section_rows
    ):
        return None
    return TableStructureHint(
        mode=mode,
        comparison_col=comparison_col,
        has_comparison_col=has_comparison_col,
        xyz_groups=xyz_groups,
        section_rows=section_rows,
        source="llm",
    )


def _comparison_col_is_anatomy(headers: list[str], column_index: int | None) -> bool:
    if column_index is None or column_index < 0 or column_index >= len(headers):
        return column_index is not None
    return bool(_BAD_COMPARISON_HEADER.search(headers[column_index] or ""))


def _row_has_xyz(
    cells: list[str],
    xyz_groups: list[tuple[int, int, int]],
    n_cols: int,
) -> bool:
    if not any(cells):
        return False
    return bool(extract_all_xyz_from_cells(cells, xyz_groups, n_cols=n_cols))


def _keep_banners_with_peaks(
    section_rows: list[TableSectionHint],
    table_element: etree._Element,
    xyz_groups: list[tuple[int, int, int]],
) -> list[TableSectionHint]:
    headers = get_headers(table_element)
    n_cols = infer_n_cols(table_element, headers)
    groups = xyz_groups or find_xyz_column_groups(headers)
    tbody = table_element.find(".//tbody")
    body_rows = tbody.findall("./tr") if tbody is not None else []
    grid = expand_tbody_grid(table_element, n_cols)
    ordered = sorted(section_rows, key=lambda section: section.row)
    kept: list[TableSectionHint] = []
    for index, section in enumerate(ordered):
        next_row = (
            ordered[index + 1].row if index + 1 < len(ordered) else len(body_rows)
        )
        has_peak = False
        for row_index in range(section.row + 1, next_row):
            if row_index < len(body_rows) and (
                is_section_row(body_rows[row_index], n_cols)
                or is_note_banner_row(body_rows[row_index], n_cols)
            ):
                continue
            cells = list(grid[row_index]) if row_index < len(grid) else []
            if _row_has_xyz(cells, groups, n_cols):
                has_peak = True
                break
        if has_peak:
            kept.append(section)
    return kept


def _coerce_mode(hint: TableStructureHint) -> TableMode | None:
    mode = hint.mode
    has_inner = any(s.role == TableSectionRole.INNER for s in hint.section_rows)
    has_outer = any(s.role == TableSectionRole.OUTER for s in hint.section_rows)
    if mode == TableMode.TWO_LEVEL and not has_inner:
        if has_outer:
            return TableMode.CONTRAST_SPANS_COL
        return TableMode.SINGLE_CONTRAST
    if (
        mode == TableMode.CONTRAST_SPANS_ROW
        and hint.comparison_col is None
        and has_outer
    ):
        return TableMode.CONTRAST_SPANS_COL
    return mode


def sanitize_structure_hint(
    hint: TableStructureHint | None,
    table_element: etree._Element | None = None,
) -> TableStructureHint | None:
    """Drop notes/empty-peak banners; coerce impossible mode+column combinations.

    Args:
        hint (TableStructureHint | None): Raw LLM or heuristic structure hint.
        table_element (etree._Element | None): Optional table used to validate banners.

    Returns:
        TableStructureHint | None: Cleaned hint, or None if input was None.
    """
    if hint is None:
        return None

    section_rows = [
        section
        for section in hint.section_rows
        if section.role != TableSectionRole.NOTE
        and not looks_like_note_section(section.label)
    ]

    comparison_col = hint.comparison_col
    has_comparison_col = hint.has_comparison_col
    headers: list[str] = []
    if table_element is not None:
        headers = get_headers(table_element)
        section_rows = _keep_banners_with_peaks(
            section_rows, table_element, list(hint.xyz_groups)
        )
        if comparison_col is not None and _comparison_col_is_anatomy(
            headers, comparison_col
        ):
            comparison_col = None
            has_comparison_col = True

    cleaned = hint.model_copy(
        update={
            "section_rows": section_rows,
            "comparison_col": comparison_col,
            "has_comparison_col": has_comparison_col,
        }
    )
    coerced = _coerce_mode(cleaned)
    if coerced is not None:
        cleaned = cleaned.model_copy(update={"mode": coerced})
    return cleaned


def extract_table_structure(
    table_element: etree._Element,
    *,
    caption: str | None = None,
    client: JSONClient,
) -> TableStructureHint | None:
    """Ask the LLM for table layout JSON, then sanitize into a parse hint.

    Args:
        table_element (etree._Element): HTML/XML ``<table>`` node to analyze.
        caption (str | None): Optional table caption for context.
        client (JSONClient): Gemini or local OpenAI-compatible JSON client.

    Returns:
        TableStructureHint | None: Sanitized layout hint, or None on failure/empty.
    """
    preview = compact_table_preview(table_element, caption=caption)
    user_prompt = f"{_INSTRUCTIONS}\n{preview}"
    try:
        data = client.generate_json(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_format=TableStructureLLMResponse,
        )
    except Exception:
        logger.exception("LLM table-structure call failed")
        return None
    return sanitize_structure_hint(hint_from_llm_json(data), table_element)


def structure_cache_key(pmid: int, table_id: str) -> str:
    return f"{int(pmid)}:{table_id}"


def structure_cache_fingerprint(*, model: str) -> str:
    """Hash of prompts + model + response schema fields."""
    schema_fields = ",".join(TableStructureLLMResponse.model_fields.keys())
    payload = "\n".join(
        [
            _SYSTEM_PROMPT,
            _INSTRUCTIONS,
            model,
            schema_fields,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def hint_to_cache_entry(hint: TableStructureHint) -> dict[str, Any]:
    return {
        "mode": hint.mode.value if hint.mode is not None else None,
        "comparison_col": hint.comparison_col,
        "has_comparison_col": hint.has_comparison_col,
        "xyz_groups": [list(group) for group in hint.xyz_groups],
        "section_rows": [
            {"row": section.row, "role": section.role.value, "label": section.label}
            for section in hint.section_rows
        ],
        "source": hint.source,
    }


def hint_from_cache_entry(entry: dict[str, Any]) -> TableStructureHint | None:
    """Rebuild a hint from a cache row, preserving ``has_comparison_col``."""
    if not isinstance(entry, dict):
        return None
    data = {
        "mode": entry.get("mode"),
        "xyz_groups": entry.get("xyz_groups") or [],
        "section_rows": entry.get("section_rows") or [],
    }
    if "comparison_col" in entry:
        data["comparison_col"] = entry.get("comparison_col")
    hint = hint_from_llm_json(data)
    if hint is None:
        return None
    updates: dict[str, Any] = {}
    if "has_comparison_col" in entry:
        updates["has_comparison_col"] = bool(entry["has_comparison_col"])
    if entry.get("source"):
        updates["source"] = str(entry["source"])
    return hint.model_copy(update=updates) if updates else hint


def load_structure_cache(
    path: Path | str,
    *,
    fingerprint: str,
) -> dict[str, dict[str, Any]]:
    """Load Option A cache; return empty tables map if missing or fingerprint mismatch."""
    cache_path = Path(path)
    if not cache_path.exists():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read LLM structure cache %s; starting empty", cache_path)
        return {}
    if not isinstance(payload, dict):
        return {}
    if payload.get("fingerprint") != fingerprint:
        logger.info(
            "LLM structure cache fingerprint mismatch (%s); ignoring stale cache",
            cache_path,
        )
        return {}
    tables = payload.get("tables") or {}
    if not isinstance(tables, dict):
        return {}
    return {
        str(key): value
        for key, value in tables.items()
        if isinstance(value, dict)
    }


def save_structure_cache(
    path: Path | str,
    *,
    fingerprint: str,
    model: str,
    tables: dict[str, dict[str, Any]],
) -> Path:
    """Write one fingerprint + tables map."""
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
