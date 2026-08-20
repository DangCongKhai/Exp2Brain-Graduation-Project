"""LLM table-structure assist: plan only, never invent coordinates."""

from __future__ import annotations

import logging
import re
from typing import Any

from lxml import etree

from src.ai.base import JSONClient
from src.schemas import (
    TableMode,
    TableSectionHint,
    TableSectionRole,
    TableStructureHint,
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

JSON keys: mode, comparison_col, xyz_groups, section_rows.
"""


def compact_table_preview(
    table: etree._Element,
    *,
    caption: str | None = None,
    max_rows: int = 40,
) -> str:
    """Plain-text preview of headers + body for the structure model."""
    headers = get_headers(table)
    n_cols = infer_n_cols(table, headers)
    lines = [f"n_cols={n_cols}", f"caption={caption or ''}"]
    lines.append("headers: " + " | ".join(f"[{i}] {h}" for i, h in enumerate(headers)))
    tbody = table.find(".//tbody")
    if tbody is None:
        return "\n".join(lines)
    for i, tr in enumerate(tbody.findall("./tr")[:max_rows]):
        cells = []
        for td in tr.xpath("./td|./th"):
            cs = td.get("colspan") or "1"
            rs = td.get("rowspan") or "1"
            txt = cell_text(td)[:80]
            flag = ""
            if cs != "1":
                flag += f" cs={cs}"
            if rs != "1":
                flag += f" rs={rs}"
            cells.append(f"{txt}{flag}")
        lines.append(f"r{i}: " + " || ".join(cells))
    return "\n".join(lines)


def _clean_section_rows(raw_rows: list[Any]) -> list[TableSectionHint]:
    section_rows: list[TableSectionHint] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        try:
            ridx = int(row.get("row"))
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
        section_rows.append(TableSectionHint(row=ridx, role=role, label=label))
    return section_rows


def hint_from_llm_json(data: dict[str, Any]) -> TableStructureHint | None:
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
    for g in data.get("xyz_groups") or []:
        if isinstance(g, (list, tuple)) and len(g) == 3:
            try:
                xyz_groups.append((int(g[0]), int(g[1]), int(g[2])))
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


def _comparison_col_is_anatomy(headers: list[str], col: int | None) -> bool:
    if col is None or col < 0 or col >= len(headers):
        return col is not None
    return bool(_BAD_COMPARISON_HEADER.search(headers[col] or ""))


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
    table: etree._Element,
    xyz_groups: list[tuple[int, int, int]],
) -> list[TableSectionHint]:
    headers = get_headers(table)
    n_cols = infer_n_cols(table, headers)
    groups = xyz_groups or find_xyz_column_groups(headers)
    tbody = table.find(".//tbody")
    body = tbody.findall("./tr") if tbody is not None else []
    grid = expand_tbody_grid(table, n_cols)
    ordered = sorted(section_rows, key=lambda s: s.row)
    kept: list[TableSectionHint] = []
    for i, section in enumerate(ordered):
        nxt = ordered[i + 1].row if i + 1 < len(ordered) else len(body)
        has_peak = False
        for r in range(section.row + 1, nxt):
            if r < len(body) and (
                is_section_row(body[r], n_cols) or is_note_banner_row(body[r], n_cols)
            ):
                continue
            cells = list(grid[r]) if r < len(grid) else []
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
    table: etree._Element | None = None,
) -> TableStructureHint | None:
    """Drop notes/empty-peak banners; coerce impossible mode+column combinations."""
    if hint is None:
        return None

    section_rows = [
        s
        for s in hint.section_rows
        if s.role != TableSectionRole.NOTE and not looks_like_note_section(s.label)
    ]

    comparison_col = hint.comparison_col
    has_comparison_col = hint.has_comparison_col
    headers: list[str] = []
    if table is not None:
        headers = get_headers(table)
        section_rows = _keep_banners_with_peaks(
            section_rows, table, list(hint.xyz_groups)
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
    table: etree._Element,
    *,
    caption: str | None = None,
    client: JSONClient,
) -> TableStructureHint | None:
    preview = compact_table_preview(table, caption=caption)
    user_prompt = f"{_INSTRUCTIONS}\n{preview}"
    try:
        data = client.generate_json(system_prompt=_SYSTEM_PROMPT, user_prompt=user_prompt)
    except Exception:
        logger.exception("LLM table-structure call failed")
        return None
    return sanitize_structure_hint(hint_from_llm_json(data), table)
