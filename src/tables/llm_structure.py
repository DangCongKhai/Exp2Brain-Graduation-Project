"""LLM table-structure assist: plan only, never invent coordinates."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from lxml import etree
from pydantic import BaseModel, Field

from src.ai.base import JSONClient, UsageMeter
from src.schemas import (
    ComparisonLabelHint,
    TableMode,
    TableSectionHint,
    TableSectionRole,
    TableStructureHint,
    TableStructureLLMResponse,
    ValidationStatus,
)
from src.tables.classify import (
    cell_text,
    expand_tbody_grid,
    get_headers,
    infer_n_cols,
    is_note_banner_row,
    is_section_row,
    looks_like_abbreviation_section,
    looks_like_non_map_banner,
    looks_like_note_section,
    strip_lettered_peer_prefix,
)
from src.tables.coords import extract_all_xyz_from_cells, find_xyz_column_groups

logger = logging.getLogger(__name__)

_VALID_MODES = {m.value for m in TableMode}

_BAD_COMPARISON_HEADER = re.compile(
    r"(?i)\b(regions?|hemisphere|area|ba|brodmann|voxel|voxels|"
    r"coordinate|[xyz]|p-?value|t-?value|z-?value|cluster|size|"
    r"l/?r|laterality|side)\b"
)

_SYSTEM_PROMPT = """\
You are an expert in extracting the LAYOUT of an fMRI peak-coordinate table.
Do not invent x,y,z numbers. Return JSON only.
"""

_INSTRUCTIONS = """\
Infer table layout from this preview.

Mode (pick exactly one):
- label_spans_col: map identity is a FULL-WIDTH BANNER row (large colspan).
  comparison_cols must be []. Peer banners (e.g. "depressed > controls" then
  "regression PHQ-9") are BOTH outer — this is NOT two_level.
- label_spans_row: map identity lives in ONE or TWO body columns, carried by rowspan,
  empty cells, or comparison_labels. Two <td>s that jointly form one label
  (e.g. task | Pre > Post) are comparison_cols [i, j] and one merged label.
  Not Region/Hemisphere/L/R/BA.
- two_level: ONLY when BOTH levels are statistical map labels
  (e.g. "Controls > ASD" then "Dev > Sta", or "(i)" subsections).
  Network names, participant ids, and anatomy lobes are NOT outer labels.
- headers_label: leaf identity comes from header parents of each xyz group.
  section_rows must be empty. comparison_cols must be [].
- single_map: whole table is one map; no banners, no identity column.
  Resting-state network maps with no A>B contrast are single_map.

comparison_cols: list of 0-based body columns that jointly form the contrast,
or []. Use [0] for a single contrast column. NEVER Region, Hemisphere, L/R, BA,
anatomy, or X/Y/Z. Anatomy rowspan is not a contrast column.

comparison_labels: {row, label} for label_spans_row (and two_level with a
contrast column). These are DATA rows that still have xyz — do NOT put them in
section_rows. List only rows where the contrast starts or changes; later region-only
rows inherit the previous label. Labels must be cleaned contrasts, not anatomy
(e.g. "1-back Pre > Post", not "1-back Pre > Post Middle temporal gyrus").
A spaced hyphen in a contrast column means minus when both sides are conditions
(ExpectEarlyGetLate - ExpectEarlyGetEarly). Do not treat glued compounds such as
pre-SMA or sub-gyral as contrasts.
Empty for banner modes.

xyz_groups: list of [x_col, y_col, z_col] (0-based). Prefer MNI/Talairach/coordinates.
Include every distinct xyz triplet (e.g. both hands). Do not include redundant xyz groups.

section_rows: {row, role, label} for full-width contrast banners that HAVE peak rows under them.
Required fields by mode:
- two_level: >=1 outer AND >=1 inner; comparison_cols [] unless a real contrast column exists
- label_spans_col: >=1 outer, no inner; comparison_cols always []; comparison_labels []
- label_spans_row: usually empty section_rows; comparison_cols is 1 or 2 real contrast columns;
  prefer comparison_labels at each contrast change
- headers_label: section_rows empty; comparison_cols []; comparison_labels []
- single_map: section_rows empty; comparison_cols []; comparison_labels []
- outer: a contrast/condition banner with xyz rows before the next banner
- inner: nested contrast under the current outer (two_level only)
- alias: short parenthetical of the PREVIOUS banner only, e.g. "(SF-W>AF-W)"
Do NOT emit:
- network / participant / subject / lobe banners (aDMN, PARTICIPANT 1, Frontal)
- "None" / n.s. / n/a / "no activations" / blank spacer rows (these are not labels)
- a contrast banner that has no x,y,z rows under it
- note rows

Return JSON matching keys: mode, comparison_cols, xyz_groups, section_rows, comparison_labels.
section_rows items: {row (int), role (outer|inner|alias|note), label (string)}.
comparison_labels items: {row (int), label (string)}.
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


def _parse_comparison_cols(raw: Any) -> list[int]:
    cols: list[int] = []
    if not isinstance(raw, (list, tuple)):
        return cols
    seen: set[int] = set()
    for item in raw:
        try:
            column_index = int(item)
        except (TypeError, ValueError):
            continue
        if column_index < 0 or column_index in seen:
            continue
        seen.add(column_index)
        cols.append(column_index)
    return cols


def _parse_comparison_labels(raw_rows: list[Any]) -> list[ComparisonLabelHint]:
    labels: list[ComparisonLabelHint] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        try:
            row_index = int(row.get("row"))
        except (TypeError, ValueError, KeyError):
            continue
        label = str(row.get("label") or "").strip()
        if not label:
            continue
        labels.append(ComparisonLabelHint(row=row_index, label=label))
    labels.sort(key=lambda item: item.row)
    return labels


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

    has_comparison_cols = "comparison_cols" in data
    comparison_cols = (
        _parse_comparison_cols(data.get("comparison_cols"))
        if has_comparison_cols
        else []
    )

    xyz_groups: list[tuple[int, int, int]] = []
    for group in data.get("xyz_groups") or []:
        if isinstance(group, (list, tuple)) and len(group) == 3:
            try:
                xyz_groups.append((int(group[0]), int(group[1]), int(group[2])))
            except (TypeError, ValueError):
                continue

    section_rows = _clean_section_rows(data.get("section_rows") or [])
    comparison_labels = _parse_comparison_labels(data.get("comparison_labels") or [])

    if (
        mode is None
        and not has_comparison_cols
        and not xyz_groups
        and not section_rows
        and not comparison_labels
    ):
        return None
    return TableStructureHint(
        mode=mode,
        comparison_cols=comparison_cols,
        has_comparison_cols=has_comparison_cols,
        xyz_groups=xyz_groups,
        section_rows=section_rows,
        comparison_labels=comparison_labels,
        source="llm",
    )


def _xyz_groups_in_table(
    xyz_groups: list[tuple[int, int, int]],
    n_cols: int,
) -> list[tuple[int, int, int]]:
    """Keep column triplets that sit inside the table.

    Args:
        xyz_groups (list[tuple[int, int, int]]): Groups from the structure model.
        n_cols (int): Width of the table, including spanned header cells.

    Returns:
        list[tuple[int, int, int]]: Groups whose x, y, and z columns are all
        in ``[0, n_cols)``. A negative index is dropped. Python would otherwise
        read it from the end of the header list.
    """
    kept: list[tuple[int, int, int]] = []
    for group in xyz_groups:
        if any(index < 0 or index >= n_cols for index in group):
            continue
        kept.append(group)
    return kept


def _comparison_col_is_anatomy(headers: list[str], column_index: int | None) -> bool:
    if column_index is None or column_index < 0 or column_index >= len(headers):
        return column_index is not None
    return bool(_BAD_COMPARISON_HEADER.search(headers[column_index] or ""))


def _drop_anatomy_comparison_cols(
    headers: list[str], column_indices: list[int]
) -> list[int]:
    return [
        column_index
        for column_index in column_indices
        if not _comparison_col_is_anatomy(headers, column_index)
    ]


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
        next_row = _banner_span_end_row(ordered, index, len(body_rows))
        has_peak = False
        for row_index in range(section.row + 1, next_row):
            if row_index < len(body_rows) and (
                is_section_row(body_rows[row_index], n_cols)
                or is_note_banner_row(body_rows[row_index], n_cols)
            ):
                continue
            cells = list(grid[row_index]) if row_index < len(grid) else []
            if _row_has_xyz(cells, groups, len(cells)):
                has_peak = True
                break
        if has_peak:
            kept.append(section)
    return kept


def _drop_grouping_chrome_rows(
    section_rows: list[TableSectionHint],
) -> list[TableSectionHint]:
    kept: list[TableSectionHint] = []
    for section in section_rows:
        if looks_like_non_map_banner(section.label):
            continue
        label = strip_lettered_peer_prefix(section.label) or section.label
        kept.append(section.model_copy(update={"label": label}))
    return kept


def _banner_span_end_row(
    ordered: list[TableSectionHint],
    index: int,
    n_body_rows: int,
) -> int:
    """Last exclusive body row owned by this banner.

    Outer banners own peaks under nested inners until the next outer.
    """
    section = ordered[index]
    if section.role == TableSectionRole.OUTER:
        for later in ordered[index + 1 :]:
            if later.role == TableSectionRole.OUTER:
                return later.row
        return n_body_rows
    if index + 1 < len(ordered):
        return ordered[index + 1].row
    return n_body_rows


def _hint_meets_mode_contract(
    mode: TableMode | None,
    section_rows: list[TableSectionHint],
    comparison_cols: list[int],
) -> bool:
    """True when leftover fields still match the declared mode."""
    has_inner = any(s.role == TableSectionRole.INNER for s in section_rows)
    has_outer = any(s.role == TableSectionRole.OUTER for s in section_rows)
    if mode is None:
        return True
    if mode == TableMode.TWO_LEVEL:
        return has_outer and has_inner
    if mode == TableMode.LABEL_SPANS_COL:
        return has_outer and not has_inner
    if mode == TableMode.LABEL_SPANS_ROW:
        return 1 <= len(comparison_cols) <= 2 and not section_rows
    if mode in (TableMode.HEADERS_LABEL, TableMode.SINGLE_MAP):
        return not section_rows and not comparison_cols
    return True


def sanitize_structure_hint(
    hint: TableStructureHint | None,
    table_element: etree._Element | None = None,
) -> TableStructureHint | None:
    """Drop notes, grouping chrome, and empty-peak banners; reject illegal layouts.

    Cleanup never rewrites the declared mode. After dropping unused fields, if
    ``mode`` no longer matches the leftover ``section_rows`` / ``comparison_cols``,
    return None so the heuristic parse is used.

    Args:
        hint (TableStructureHint | None): Raw LLM or heuristic structure hint.
        table_element (etree._Element | None): Optional table used to validate banners.

    Returns:
        TableStructureHint | None: Cleaned hint, or None if input is None or
        the leftover fields violate the mode contract.
    """
    if hint is None:
        return None

    section_rows = [
        section
        for section in hint.section_rows
        if section.role != TableSectionRole.NOTE
        and not looks_like_note_section(section.label)
    ]
    section_rows = _drop_grouping_chrome_rows(section_rows)

    comparison_cols = list(hint.comparison_cols)
    has_comparison_cols = hint.has_comparison_cols
    comparison_labels = list(hint.comparison_labels)
    mode = hint.mode
    headers: list[str] = []
    xyz_groups = list(hint.xyz_groups)
    if table_element is not None:
        headers = get_headers(table_element)
        n_cols = infer_n_cols(table_element, headers)
        xyz_groups = _xyz_groups_in_table(xyz_groups, n_cols)
        section_rows = _keep_banners_with_peaks(
            section_rows, table_element, xyz_groups
        )
        if comparison_cols:
            comparison_cols = _drop_anatomy_comparison_cols(headers, comparison_cols)
            has_comparison_cols = True

    if mode == TableMode.HEADERS_LABEL:
        section_rows = []
        comparison_cols = []
        comparison_labels = []
        has_comparison_cols = True
    elif mode == TableMode.SINGLE_MAP:
        section_rows = []
        comparison_cols = []
        comparison_labels = []
        has_comparison_cols = True
    elif mode == TableMode.LABEL_SPANS_COL:
        comparison_cols = []
        comparison_labels = []
        has_comparison_cols = True

    if not _hint_meets_mode_contract(mode, section_rows, comparison_cols):
        return None

    return hint.model_copy(
        update={
            "mode": mode,
            "section_rows": section_rows,
            "comparison_cols": comparison_cols,
            "has_comparison_cols": has_comparison_cols,
            "comparison_labels": comparison_labels,
            "xyz_groups": xyz_groups,
        }
    )


def should_ask_structure_llm(
    *,
    status: str,
    xyz_groups: list[Any] | tuple[Any, ...],
    cache_key: str,
    misses: list[str] | set[str],
) -> bool:
    """True when the structure LLM may still recover coordinates.

    Skip when peaks already match, no xyz columns were found, or this table
    already missed under the current fingerprint.
    """
    if status == ValidationStatus.EXACT_MATCH.value:
        return False
    if not xyz_groups:
        return False
    if cache_key in misses:
        return False
    return True


def extract_table_structure(
    table_element: etree._Element,
    *,
    caption: str | None = None,
    client: JSONClient,
    usage_meter: UsageMeter | None = None,
) -> TableStructureHint | None:
    """Ask the LLM for table layout JSON, then sanitize into a parse hint.

    Args:
        table_element (etree._Element): HTML/XML ``<table>`` node to analyze.
        caption (str | None): Optional table caption for context.
        client (JSONClient): Gemini or local OpenAI-compatible JSON client.
        usage_meter (UsageMeter | None): Optional accumulator for this HTTP call.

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
    if usage_meter is not None:
        usage_meter.add(getattr(client, "last_usage", None), job="structure")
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
        "comparison_cols": list(hint.comparison_cols),
        "has_comparison_cols": hint.has_comparison_cols,
        "xyz_groups": [list(group) for group in hint.xyz_groups],
        "section_rows": [
            {"row": section.row, "role": section.role.value, "label": section.label}
            for section in hint.section_rows
        ],
        "comparison_labels": [
            {"row": item.row, "label": item.label}
            for item in hint.comparison_labels
        ],
        "source": hint.source,
    }


def hint_from_cache_entry(entry: dict[str, Any]) -> TableStructureHint | None:
    """Rebuild a hint from a cache row, preserving ``has_comparison_cols``."""
    if not isinstance(entry, dict):
        return None
    data = {
        "mode": entry.get("mode"),
        "xyz_groups": entry.get("xyz_groups") or [],
        "section_rows": entry.get("section_rows") or [],
        "comparison_labels": entry.get("comparison_labels") or [],
    }
    if "comparison_cols" in entry:
        data["comparison_cols"] = entry.get("comparison_cols")
    elif "comparison_col" in entry:
        raw_col = entry.get("comparison_col")
        data["comparison_cols"] = [] if raw_col is None else [raw_col]
    hint = hint_from_llm_json(data)
    if hint is None:
        return None
    updates: dict[str, Any] = {}
    if "has_comparison_cols" in entry:
        updates["has_comparison_cols"] = bool(entry["has_comparison_cols"])
    elif "has_comparison_col" in entry:
        updates["has_comparison_cols"] = bool(entry["has_comparison_col"])
    if entry.get("source"):
        updates["source"] = str(entry["source"])
    return hint.model_copy(update=updates) if updates else hint


class StructureCache(BaseModel):
    tables: dict[str, dict[str, Any]] = Field(default_factory=dict)
    misses: list[str] = Field(default_factory=list)


def load_structure_cache(
    path: Path | str,
    *,
    fingerprint: str,
) -> StructureCache:
    """Load Option A cache; empty tables and misses if missing or fingerprint mismatch."""
    cache_path = Path(path)
    if not cache_path.exists():
        return StructureCache()
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read LLM structure cache %s; starting empty", cache_path)
        return StructureCache()
    if not isinstance(payload, dict):
        return StructureCache()
    if payload.get("fingerprint") != fingerprint:
        logger.info(
            "LLM table-structure cache fingerprint mismatch (%s); ignoring stale cache",
            cache_path,
        )
        return StructureCache()
    tables = payload.get("tables") or {}
    if not isinstance(tables, dict):
        tables = {}
    raw_misses = payload.get("misses") or []
    misses = [str(key) for key in raw_misses] if isinstance(raw_misses, list) else []
    return StructureCache(
        tables={
            str(key): value
            for key, value in tables.items()
            if isinstance(value, dict)
        },
        misses=misses,
    )


def save_structure_cache(
    path: Path | str,
    *,
    fingerprint: str,
    model: str,
    tables: dict[str, dict[str, Any]],
    misses: list[str] | None = None,
) -> Path:
    """Write one fingerprint + tables map + miss ids."""
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": fingerprint,
        "model": model,
        "tables": tables,
        "misses": list(misses or []),
    }
    cache_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return cache_path
