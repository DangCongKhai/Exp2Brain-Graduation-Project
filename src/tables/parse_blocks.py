"""Leaf-block state machine over original-table XML."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Generator, Sequence

from lxml import etree

from src.schemas import (
    BlockLabels,
    LeafBlock,
    ParsedTable,
    TableMode,
    TableSectionRole,
    TableStructureHint,
)
from src.tables.chrome import (
    BannerKind,
    classify_banner_label,
    resolve_comparison_cell_label,
    resolve_leaf_label,
)
from src.tables.classify import (
    _looks_numeric_or_ns,
    analyze_table_layout,
    banner_text_role,
    cell_text,
    expand_tbody_grid,
    is_note_banner_row,
    is_section_row,
    looks_like_abbreviation_section,
    looks_like_inner_section,
    looks_like_map_label,
    strip_lettered_peer_prefix,
)
from src.tables.coords import (
    detect_coordinate_space,
    extract_all_xyz_from_cells,
    extract_xyz_list_from_cells,
    normalize_text,
    slugify,
    split_header_leaf_label,
    split_xyz_triplet,
    to_float,
    xyz_group_stem,
)
from src.tables.llm_coord_space import normalize_coordinate_space
from src.tables.validate import as_coord_set

_TABLE_NOTES_MAX_CHARS = 800


def _coordinate_space_from_table(
    *,
    hint: str | None,
    caption: str | None,
    table_notes: str,
    table_label: str | None,
    headers: list[str],
) -> str:
    hinted = normalize_coordinate_space(hint)
    if hinted in {"MNI", "Talairach"}:
        return hinted
    return detect_coordinate_space(
        caption, table_notes, table_label, " ".join(headers)
    )


def _block_id(mode: TableMode, outer: str | None, inner: str | None) -> str:
    if mode == TableMode.TWO_LEVEL:
        if outer and inner:
            return slugify(f"{outer}__{inner}")
        return slugify(outer or inner)
    if mode == TableMode.HEADERS_LABEL:
        if outer and inner:
            return slugify(f"{outer}__{inner}")
        return slugify(inner or outer)
    if mode == TableMode.LABEL_SPANS_ROW:
        if outer and inner:
            return slugify(f"{outer}__{inner}")
        return slugify(inner)
    if mode == TableMode.LABEL_SPANS_COL:
        return slugify(outer)
    return "default"


def _join_comparison_cells(cells: list[str], column_indices: list[int]) -> str:
    parts: list[str] = []
    for column_index in column_indices:
        if 0 <= column_index < len(cells):
            text = cells[column_index].strip()
            if text:
                parts.append(text)
    return " ".join(parts)


def _resolved_spanning_cell(
    text: str,
    *,
    headers: list[str],
    caption: str | None,
) -> str | None:
    """Return a leaf label for a leading cell, or None for stats/chrome/headers."""
    normalized = normalize_text(text)
    if not normalized or _looks_numeric_or_ns(normalized):
        return None
    header_names = {
        normalize_text(header).lower()
        for header in headers
        if normalize_text(header)
    }
    if normalized.lower() in header_names:
        return None
    return resolve_comparison_cell_label(normalized, caption)


def _rightmost_spanning_label(
    cells: list[str],
    *,
    leading_end: int,
    caption: str | None,
    headers: list[str],
    last_spanning_by_column: dict[int, str],
) -> str | None:
    """Carry forward leading labels; return the rightmost spanning text.

    When the contrast column is empty, this is the representative label from
    columns to the left (including prior rows).
    """
    for column_index in range(min(leading_end, len(cells))):
        resolved = _resolved_spanning_cell(
            cells[column_index], headers=headers, caption=caption
        )
        if resolved:
            last_spanning_by_column[column_index] = resolved
    for column_index in range(leading_end - 1, -1, -1):
        label = last_spanning_by_column.get(column_index)
        if label:
            return label
    return None


# "K Hit > R Hit (nothing)", "SAD > HC - none", "... N/A": a contrast with no peaks.
_EMPTY_RESULT_BANNER = re.compile(
    r"(?i)\bnone\b|\bnothing\b|n/a\s*$|no\s+(?:suprathreshold|significant)"
)


def _full_width_heading(
    table_row: etree._Element, n_cols: int, caption: str | None
) -> str | None:
    """Text of a one-cell row spanning the table, e.g. "EXPERTS".

    Group names like "EXPERTS" or "At-risk" do not look like contrasts, so
    only notes and anatomy/network chrome are rejected here.
    """
    tds = table_row.findall("./td")
    if len(tds) != 1:
        return None
    colspan = int(tds[0].get("colspan") or 1)
    if colspan < max(n_cols - 1, 1):
        return None
    text = cell_text(tds[0])
    if not text or split_xyz_triplet(text) is not None:
        return None
    if banner_text_role(text) in {"note", "chrome"}:
        return None
    return resolve_leaf_label(text, caption) or normalize_text(text) or None


def prefer_neuroquery_coords_for_single_map(
    parsed: ParsedTable,
    expected: set[tuple[float, float, float]],
) -> ParsedTable:
    """For ``single_map`` tables, replace peak coords with NeuroQuery when present.

    Multi-contrast layouts keep parser coords. When NeuroQuery has no peaks for
    this table, the parsed coordinates are left unchanged.
    """
    if parsed.mode != TableMode.SINGLE_MAP:
        return parsed
    coords = sorted(as_coord_set(expected))
    if not coords:
        return parsed
    if parsed.blocks:
        template = parsed.blocks[0]
        block = template.model_copy(update={"coordinates": coords})
    else:
        block = LeafBlock(
            block_id="default",
            labels=BlockLabels(),
            coordinates=coords,
        )
    return parsed.model_copy(
        update={
            "blocks": [block],
            "structure_source": (
                f"{parsed.structure_source}+neuroquery"
                if parsed.structure_source
                else "neuroquery"
            ),
        }
    )


def _guess_xyz_groups_from_body(
    table_element: etree._Element, n_cols: int
) -> list[tuple[int, int, int]]:
    """Fallback: find column index groups that look like numeric x,y,z."""
    tbody = table_element.find(".//tbody")
    if tbody is None:
        return []

    for table_row in tbody.findall("./tr"):
        cells = table_row.findall("./td")
        for column_index, cell in enumerate(cells):
            if split_xyz_triplet(cell_text(cell)):
                return [(column_index, column_index, column_index)]

    best_start: int | None = None
    best_score = 0
    for start_column in range(max(n_cols - 2, 0)):
        count = 0
        for table_row in tbody.findall("./tr"):
            cells = table_row.findall("./td")
            if len(cells) <= start_column + 2:
                continue
            if (
                to_float(cell_text(cells[start_column])) is not None
                and to_float(cell_text(cells[start_column + 1])) is not None
                and to_float(cell_text(cells[start_column + 2])) is not None
            ):
                count += 1
        if count > best_score:
            best_score = count
            best_start = start_column
    if best_start is not None and best_score >= 1:
        return [(best_start, best_start + 1, best_start + 2)]
    return []


def parse_table_element(
    table_element: etree._Element,
    *,
    table_id: str,
    table_label: str | None = None,
    caption: str | None = None,
    table_notes: str = "",
    structure_hint: TableStructureHint | None = None,
    coordinate_space_hint: str | None = None,
) -> ParsedTable:
    """Parse one HTML/XML table into leaf experiment blocks with coordinates.

    Args:
        table_element (etree._Element): The ``<table>`` node to parse.
        table_id (str): Stable table identifier from extracted-tables XML.
        table_label (str | None): Optional human-readable table label.
        caption (str | None): Optional caption text.
        table_notes (str): Optional ``table-wrap-foot`` legend/abbreviations.
        structure_hint (TableStructureHint | None): Optional LLM/heuristic overlay.
        coordinate_space_hint (str | None): Pubget article-level space, if known.

    Returns:
        ParsedTable: Mode, blocks, coordinates, and a row-level debug trace.
    """
    layout = analyze_table_layout(table_element)
    headers = layout.headers
    mode, label_col, xyz_groups = (
        layout.mode,
        layout.label_col,
        layout.xyz_groups,
    )
    label_cols: list[int] = [label_col] if label_col is not None else []
    n_cols = layout.n_cols
    structure_source = "heuristic"

    
    if structure_hint is not None:
        structure_source = structure_hint.source or "llm"
        if structure_hint.mode is not None:
            mode = structure_hint.mode
        if structure_hint.has_comparison_cols:
            label_cols = list(structure_hint.comparison_cols)
        if structure_hint.xyz_groups:
            xyz_groups = list(structure_hint.xyz_groups)

    comparison_label_by_row = {
        item.row: item.label
        for item in (structure_hint.comparison_labels if structure_hint else [])
        if item.label
    }

    section_by_row = {
        section.row: section
        for section in (structure_hint.section_rows if structure_hint else [])
    }

    if not xyz_groups:
        xyz_groups = _guess_xyz_groups_from_body(table_element, n_cols)

    last_spanning_by_column: dict[int, str] = {}
    if label_cols:
        leading_end = max(label_cols) + 1
    elif xyz_groups:
        leading_end = min(group[0] for group in xyz_groups)
    else:
        leading_end = 0

    coordinate_space=_coordinate_space_from_table(
        hint=coordinate_space_hint,
        caption=caption,
        table_notes=table_notes,
        table_label=table_label,
        headers=headers,
    )
    # No coordinate columns → skip peak extraction (empty blocks)
    if not xyz_groups:
        return ParsedTable(
            table_id=table_id,
            table_label=table_label,
            caption=caption,
            table_notes=table_notes,
            mode=mode,
            comparison_cols=label_cols,
            xyz_groups=[],
            coordinate_space=coordinate_space,
            blocks=[],
            row_trace=[],
            structure_source=structure_source,
        )

    group_labels = (
        list(layout.xyz_group_labels)
        if layout.xyz_group_labels and len(layout.xyz_group_labels) == len(xyz_groups)
        else [xyz_group_stem(headers, group) for group in xyz_groups]
    )
    blocks: list[LeafBlock] = []
    row_trace: list[dict[str, Any]] = []
    outer_label: str | None = None
    inner_label: str | None = None
    current_coords: list[tuple[float, float, float]] = []
    all_peaks: list[tuple[float, float, float]] = []
    current_key: tuple[str | None, str | None] | None = None
    last_was_section = False
    nested_banner_mode = mode == TableMode.TWO_LEVEL and not label_cols
    if mode == TableMode.LABEL_SPANS_ROW and label_cols and headers:
        header_column = label_cols[0] # Headers might contain contrast label
        if 0 <= header_column < len(headers):
            inner_label = resolve_leaf_label(headers[header_column], caption)
    if mode == TableMode.LABEL_SPANS_COL:
        for header in headers:
            if not looks_like_map_label(header):
                continue
            outer_label = resolve_leaf_label(header, caption)
            break

    def flush() -> None:
        nonlocal current_coords, current_key
        if current_key is None:
            current_coords = []
            return
        outer, inner = current_key
        if not current_coords:
            current_key = None
            return
        block_id = _block_id(mode, outer, inner)
        for existing in blocks:
            if existing.block_id == block_id:
                existing.coordinates.extend(current_coords)
                current_coords = []
                current_key = None
                return

        blocks.append(
            LeafBlock(
                block_id=block_id,
                labels=BlockLabels(outer=outer, inner=inner),
                coordinates=list(current_coords),
            )
        )

        current_coords = []
        current_key = None

    def set_key(key: tuple[str | None, str | None]) -> None:
        nonlocal current_key
        outer, inner = key
        if mode == TableMode.SINGLE_MAP:
            key = (None, None)
        elif mode == TableMode.LABEL_SPANS_COL:
            key = (outer, None) if outer else (None, None)
        elif mode == TableMode.LABEL_SPANS_ROW:
            if inner is None:
                return
            key = (outer, inner)
        elif mode == TableMode.TWO_LEVEL:
            if outer is None and inner is None:
                key = (None, None)
            else:
                key = (outer, inner)
        elif mode == TableMode.HEADERS_LABEL:
            if outer is None and inner is None:
                return
            key = (outer, inner)
        else:
            return

        if current_key is None:
            current_key = key
        elif current_key != key:
            flush()
            current_key = key

    def ensure_block() -> None:
        if mode == TableMode.SINGLE_MAP:
            set_key((None, None))
        elif mode == TableMode.LABEL_SPANS_COL:
            set_key((outer_label, None))
        elif mode == TableMode.LABEL_SPANS_ROW:
            set_key((None, inner_label))
        elif mode == TableMode.HEADERS_LABEL:
            return  # handled per xyz group
        else:
            set_key((outer_label, inner_label))

    def handle_section(label: str, *, followed_by_banner: bool = False) -> None:
        nonlocal outer_label, inner_label, last_was_section
        # Alias banner: merge into current outer, do not start a new leaf level
        if looks_like_abbreviation_section(label) and outer_label is not None:
            if label not in outer_label:
                outer_label = f"{outer_label} {label}"
            last_was_section = True
            return

        kind = classify_banner_label(label)
        if kind == BannerKind.LETTERED:
            resolved = resolve_leaf_label(label, caption)
            if resolved is None:
                last_was_section = False
                return
            flush()
            outer_label = resolved
            inner_label = None
            last_was_section = True
            return

        resolved = resolve_leaf_label(label, caption)
        if resolved is None:
            last_was_section = False
            return

        flush()
        if nested_banner_mode:
            if last_was_section:
                inner_label = resolved
            elif followed_by_banner and not _EMPTY_RESULT_BANNER.search(resolved):
                # A banner stacked on another banner opens a new group.
                outer_label = resolved
                inner_label = None
            elif outer_label is not None and looks_like_inner_section(resolved):
                inner_label = resolved
            else:
                outer_label = resolved
                inner_label = None
        else:
            outer_label = resolved
            inner_label = None
        last_was_section = True

    def append_peaks(peaks: list[tuple[float, float, float]]) -> None:
        nonlocal current_coords, current_key
        if not peaks:
            return
        ensure_block()
        if current_key is not None or mode == TableMode.SINGLE_MAP:
            if mode == TableMode.SINGLE_MAP and current_key is None:
                current_key = (None, None)
            current_coords.extend(peaks)

    def append_header_group_peaks(cells: list[str]) -> list[tuple[float, float, float]]:
        """One leaf per xyz group (contrast × optional field strength)."""
        nonlocal current_coords, current_key
        found: list[tuple[float, float, float]] = []
        for group, stem in zip(xyz_groups, group_labels):
            group_peaks = extract_xyz_list_from_cells(cells, group)
            if not group_peaks:
                continue
            found.extend(group_peaks)
            field, contrast = split_header_leaf_label(stem)
            set_key((field, contrast))
            if current_key is not None:
                current_coords.extend(group_peaks)
        return found

    # Use expanded grid so rowspan contrast labels appear on every covered row
    grid = expand_tbody_grid(table_element, n_cols)
    tbody = table_element.find(".//tbody")
    body_rows = tbody.findall("./tr") if tbody is not None else []
    banner_row_indices = {
        row_index
        for row_index, table_row in enumerate(body_rows)
        if is_section_row(table_row, n_cols)
        or _full_width_heading(table_row, n_cols, caption) is not None
    }

    for row_index, table_row in enumerate(body_rows):
        hinted = section_by_row.get(row_index)
        if hinted is not None:
            label = hinted.label or cell_text(table_row.find("./td"))
            label = strip_lettered_peer_prefix(label)
            if hinted.role == TableSectionRole.NOTE:
                row_trace.append(
                    {
                        "row": row_index,
                        "type": "note",
                        "outer": outer_label,
                        "inner": inner_label,
                    }
                )
                continue
            if hinted.role == TableSectionRole.ALIAS:
                if outer_label is not None and label and label not in outer_label:
                    outer_label = f"{outer_label} {label}"
                last_was_section = True
                row_trace.append(
                    {
                        "row": row_index,
                        "type": "section",
                        "outer": outer_label,
                        "inner": inner_label,
                    }
                )
                continue
            if hinted.role == TableSectionRole.INNER:
                resolved = resolve_leaf_label(label, caption)
                if resolved is None:
                    last_was_section = False
                    row_trace.append(
                        {
                            "row": row_index,
                            "type": "section",
                            "outer": outer_label,
                            "inner": inner_label,
                        }
                    )
                    continue
                flush()
                inner_label = resolved
                last_was_section = True
                row_trace.append(
                    {
                        "row": row_index,
                        "type": "section",
                        "outer": outer_label,
                        "inner": inner_label,
                    }
                )
                continue
            # outer
            handle_section(label)
            row_trace.append(
                {
                    "row": row_index,
                    "type": "section",
                    "outer": outer_label,
                    "inner": inner_label,
                }
            )
            continue

        if is_note_banner_row(table_row, n_cols):
            row_trace.append(
                {
                    "row": row_index,
                    "type": "note",
                    "outer": outer_label,
                    "inner": inner_label,
                }
            )
            continue

        if is_section_row(table_row, n_cols):
            label = strip_lettered_peer_prefix(cell_text(table_row.find("./td")))
            handle_section(
                label, followed_by_banner=(row_index + 1) in banner_row_indices
            )
            row_trace.append(
                {
                    "row": row_index,
                    "type": "section",
                    "outer": outer_label,
                    "inner": inner_label,
                }
            )
            continue

        if row_index < len(grid):
            cells = list(grid[row_index])
        else:
            cells = [cell_text(td) for td in table_row.findall("./td")]

        if not any(cells):
            continue

        if nested_banner_mode:
            heading = _full_width_heading(table_row, n_cols, caption)
            if heading is not None:
                flush()
                outer_label = heading
                inner_label = None
                last_was_section = True
                row_trace.append(
                    {
                        "row": row_index,
                        "type": "section",
                        "outer": outer_label,
                        "inner": inner_label,
                    }
                )
                continue

        last_was_section = False

        if mode in (TableMode.LABEL_SPANS_ROW, TableMode.TWO_LEVEL):
            map_label = None
            if row_index in comparison_label_by_row:
                map_label = comparison_label_by_row[row_index]
            elif comparison_label_by_row:
                map_label = None
            elif label_cols:
                map_label = _join_comparison_cells(cells, label_cols) or None
            if map_label:
                map_label = resolve_comparison_cell_label(map_label, caption)
            # Under nested banners, text beside a peak is anatomy, not a map.
            if not comparison_label_by_row and not nested_banner_mode:
                spanning_label = _rightmost_spanning_label(
                    cells,
                    leading_end=leading_end,
                    caption=caption,
                    headers=headers,
                    last_spanning_by_column=last_spanning_by_column,
                )
                if map_label is None:
                    map_label = spanning_label
            if map_label and map_label != inner_label:
                flush()
                inner_label = map_label

        if mode == TableMode.HEADERS_LABEL:
            peaks = append_header_group_peaks(cells)
        elif (
            mode == TableMode.LABEL_SPANS_ROW
            and len(xyz_groups) > 1
            and len({s for s in group_labels if s}) >= 2
        ):
            # Row label × header group (e.g. 1.5 T / 3 T)
            peaks = []
            for group, stem in zip(xyz_groups, group_labels):
                group_peaks = extract_xyz_list_from_cells(cells, group)
                if not group_peaks:
                    continue
                peaks.extend(group_peaks)
                field, rest = split_header_leaf_label(stem)
                outer = field or stem
                set_key((outer, inner_label))
                if current_key is not None:
                    current_coords.extend(group_peaks)
        else:
            peaks = extract_all_xyz_from_cells(cells, xyz_groups, n_cols=len(cells))
            if peaks:
                append_peaks(peaks)

        all_peaks.extend(peaks)
        row_trace.append(
            {
                "row": row_index,
                "type": "data",
                "outer": outer_label,
                "inner": inner_label,
                "xyz": peaks,
                "n_cells": len(cells),
            }
        )

    flush()

    if mode == TableMode.SINGLE_MAP and not blocks and current_coords:
        blocks.append(
            LeafBlock(
                block_id="default",
                labels=BlockLabels(),
                coordinates=list(current_coords),
            )
        )

    # Every row label was a statistic or other chrome, so the keyed path
    # created no block and would have dropped the peaks.
    if not blocks and all_peaks:
        blocks.append(
            LeafBlock(
                block_id="default",
                labels=BlockLabels(),
                coordinates=list(all_peaks),
            )
        )
        mode = TableMode.SINGLE_MAP
        row_trace.append(
            {
                "type": "demoted_single_map",
                "n_peaks": len(all_peaks),
                "reason": "rejected_row_labels",
            }
        )

    return ParsedTable(
        table_id=table_id,
        table_label=table_label,
        caption=caption,
        table_notes=table_notes,
        mode=mode,
        comparison_cols=label_cols,
        xyz_groups=list(xyz_groups),
        coordinate_space=coordinate_space,
        blocks=blocks,
        row_trace=row_trace,
        structure_source=structure_source,
    )


def load_extracted_tables(tables_xml_path: Path | str) -> list[etree._Element]:
    tree = etree.parse(str(tables_xml_path))
    return list(tree.iterfind(".//extracted-table"))


def _local_tag_name(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def extract_table_wrap_notes(extracted: etree._Element) -> str:
    """Return ``table-wrap-foot`` text from a pubget extracted-table node.

    Args:
        extracted (etree._Element): One ``<extracted-table>`` element.

    Returns:
        str: Normalized footnote/legend text, truncated to 800 characters.
    """
    wrap = None
    for element in extracted.iter():
        if _local_tag_name(element.tag) == "table-wrap":
            wrap = element
            break
    if wrap is None:
        return ""
    return notes_from_table_wrap(wrap)


def notes_from_table_wrap(wrap: etree._Element) -> str:
    """Return truncated ``table-wrap-foot`` text from one ``table-wrap``.

    Args:
        wrap (etree._Element): One JATS ``table-wrap`` element.

    Returns:
        str: Normalized footnote text, or an empty string.
    """
    foot = None
    for element in wrap.iter():
        if _local_tag_name(element.tag) == "table-wrap-foot":
            foot = element
            break
    if foot is None:
        return ""
    text = " ".join("".join(foot.itertext()).split())
    if len(text) > _TABLE_NOTES_MAX_CHARS:
        return text[:_TABLE_NOTES_MAX_CHARS].rstrip() + "…"
    return text


def _child_text(element: etree._Element, local_name: str) -> str | None:
    for child in element:
        if _local_tag_name(child.tag) == local_name:
            text = " ".join("".join(child.itertext()).split())
            return text or None
    return None


def _iter_local_elements(root: etree._Element, local_name: str):
    for element in root.iter():
        if _local_tag_name(element.tag) == local_name:
            yield element


def _iter_pubget_tables(root: etree._Element) -> Generator[dict[str, Any], None, None]:
    for extracted in _iter_local_elements(root, "extracted-table"):
        table_id = extracted.findtext("table-id") or ""
        table_label = extracted.findtext("table-label")
        caption = extracted.findtext("table-caption")
        table_notes = extract_table_wrap_notes(extracted)
        table_element = extracted.find(".//original-table//{*}table")
        if table_element is None:
            table_element = extracted.find(".//transformed-table//{*}table")
        if table_element is None:
            continue
        yield {
            "table_element": table_element,
            "table_id": table_id,
            "table_label": table_label,
            "caption": caption,
            "table_notes": table_notes,
        }


def _iter_jats_tables(root: etree._Element) -> Generator[dict[str, Any], None, None]:
    for wrap in root:
        if _local_tag_name(wrap.tag) != "table-wrap":
            continue
        table_element = None
        for element in wrap.iter():
            if element is wrap:
                continue
            if _local_tag_name(element.tag) == "table":
                table_element = element
                break
        if table_element is None:
            continue
        yield {
            "table_element": table_element,
            "table_id": wrap.get("id") or "",
            "table_label": _child_text(wrap, "label"),
            "caption": _child_text(wrap, "caption"),
            "table_notes": notes_from_table_wrap(wrap),
        }


def iter_extracted_tables(
    tables_xml_path: Path | str,
) -> Generator[dict[str, Any], None, None]:
    """Yield one dict per extractable ``<table>`` in tables.xml.

    Each item has keys ``table_element``, ``table_id``, ``table_label``,
    ``caption``, ``table_notes``. Pubget files use ``extracted-table``.
    The papers_data files use JATS ``table-wrap`` elements.
    """
    tree = etree.parse(str(tables_xml_path))
    root = tree.getroot()
    if _local_tag_name(root.tag) == "extracted-tables-set" or any(
        _local_tag_name(element.tag) == "extracted-table" for element in root.iter()
    ):
        yield from _iter_pubget_tables(root)
        return
    yield from _iter_jats_tables(root)


_ROMAN_TABLE_NUMBERS = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
    "xiii": 13,
    "xiv": 14,
    "xv": 15,
}


def normalize_table_label(table_label: str | None) -> str:
    """Normalize a printed table label for unique equality checks.

    Args:
        table_label (str | None): NeuroQuery table name or XML label.

    Returns:
        str: Lowercased label with normalized spaces and separators.
    """
    if not table_label:
        return ""
    normalized = (
        table_label.replace("\xa0", " ")
        .replace("\u2009", " ")
        .replace("\u202f", " ")
    )
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    normalized = normalized.rstrip(":.")
    normalized = re.sub(r"^table[\s.\-]+", "table ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def table_label_key(
    table_label: str | None,
) -> tuple[str, int, str | None] | None:
    """Parse a printed label into family, number, and optional panel.

    Args:
        table_label (str | None): NeuroQuery table name or XML label.

    Returns:
        tuple[str, int, str | None] | None: ``(family, number, panel)``,
        or None when the label is not a unique table identity.
    """
    normalized = normalize_table_label(table_label)
    if not normalized.startswith("table "):
        return None
    remainder = normalized[6:].strip()
    if not remainder:
        return None

    appendix_match = re.fullmatch(
        r"([a-z])(?:[\s.\-]*)(\d+)([a-z])?",
        remainder,
    )
    if appendix_match is not None:
        return (
            appendix_match.group(1),
            int(appendix_match.group(2)),
            appendix_match.group(3),
        )

    main_match = re.fullmatch(r"(\d+)(?:[\s.\-]*([a-z]))?", remainder)
    if main_match is not None:
        return ("", int(main_match.group(1)), main_match.group(2))

    roman_number = _ROMAN_TABLE_NUMBERS.get(remainder)
    if roman_number is not None:
        return ("", roman_number, None)
    return None


def _unique_matching_table(
    matching_tables: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if len(matching_tables) == 1:
        return matching_tables[0]
    return None


def select_extracted_table(
    extracted_tables: Sequence[dict[str, Any]],
    *,
    table_id: str,
    table_name: str | None = None,
) -> dict[str, Any] | None:
    """Pick the extracted table for one NeuroQuery id.

    The table id wins. Label fallback requires a unique printed identity:
    either one exact normalized label, or one structured key such as
    ``Table 1`` / ``Table I``. Substring and table-order matches are refused.

    Args:
        extracted_tables: Tables from one tables XML file.
        table_id: NeuroQuery / pubget table id.
        table_name: Printed label from NeuroQuery, if any.

    Returns:
        The matching extracted-table dict, or None.
    """
    tables = list(extracted_tables)
    for extracted in tables:
        if extracted.get("table_id") == table_id:
            return extracted

    normalized_table_name = normalize_table_label(table_name)
    if normalized_table_name:
        matching_tables = [
            extracted
            for extracted in tables
            if normalize_table_label(extracted.get("table_label"))
            == normalized_table_name
        ]
        unique_label_match = _unique_matching_table(matching_tables)
        if unique_label_match is not None:
            return unique_label_match
        if matching_tables:
            return None

    table_key = table_label_key(table_name)
    if table_key is None:
        return None
    matching_tables = [
        extracted
        for extracted in tables
        if table_label_key(extracted.get("table_label")) == table_key
    ]
    return _unique_matching_table(matching_tables)


def parse_tables_xml(tables_xml_path: Path | str) -> list[ParsedTable]:
    """Parse every extractable table in tables.xml into ``ParsedTable`` objects."""
    return [
        parse_table_element(
            extracted["table_element"],
            table_id=extracted["table_id"],
            table_label=extracted["table_label"],
            caption=extracted["caption"],
            table_notes=extracted.get("table_notes") or "",
        )
        for extracted in iter_extracted_tables(tables_xml_path)
    ]


def parse_table_by_id(
    tables_xml_path: Path | str, table_id: str
) -> ParsedTable | None:
    for parsed in parse_tables_xml(tables_xml_path):
        if parsed.table_id == table_id:
            return parsed
    return None
