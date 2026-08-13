"""Leaf-block state machine over original-table XML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lxml import etree

from src.schemas import BlockLabels, LeafBlock, ParsedTable, TableMode
from src.tables.classify import (
    cell_text,
    classify_table,
    expand_tbody_grid,
    get_headers,
    infer_n_cols,
    is_note_banner_row,
    is_section_row,
    looks_like_inner_section,
)
from src.tables.coords import (
    detect_coordinate_space,
    extract_all_xyz_from_cells,
    extract_xyz_from_cells,
    find_xyz_column_groups,
    score_xyz_groups,
    slugify,
    split_header_leaf_label,
    split_xyz_triplet,
    to_float,
    xyz_group_stem,
)


def _block_id(mode: TableMode, outer: str | None, inner: str | None) -> str:
    if mode == TableMode.TWO_LEVEL:
        return slugify(f"{outer or 'section'}__{inner or 'contrast'}")
    if mode == TableMode.HEADERS_CONTRAST:
        if outer and inner:
            return slugify(f"{outer}__{inner}")
        return slugify(inner or outer)
    if mode == TableMode.CONTRAST_SPANS_ROW:
        if outer and inner:
            return slugify(f"{outer}__{inner}")
        return slugify(inner)
    if mode == TableMode.CONTRAST_SPANS_COL:
        return slugify(outer)
    return "default"


def _guess_xyz_groups_from_body(
    table: etree._Element, n_cols: int
) -> list[tuple[int, int, int]]:
    """Fallback: find column index groups that look like numeric x,y,z."""
    tbody = table.find(".//tbody")
    if tbody is None:
        return []

    for tr in tbody.findall("./tr"):
        tds = tr.findall("./td")
        for i, td in enumerate(tds):
            if split_xyz_triplet(cell_text(td)):
                return [(i, i, i)]

    best_i: int | None = None
    best_score = 0
    for i in range(max(n_cols - 2, 0)):
        count = 0
        for tr in tbody.findall("./tr"):
            tds = tr.findall("./td")
            if len(tds) <= i + 2:
                continue
            if (
                to_float(cell_text(tds[i])) is not None
                and to_float(cell_text(tds[i + 1])) is not None
                and to_float(cell_text(tds[i + 2])) is not None
            ):
                count += 1
        if count > best_score:
            best_score = count
            best_i = i
    if best_i is not None and best_score >= 1:
        return [(best_i, best_i + 1, best_i + 2)]
    return []


def parse_table_element(
    table: etree._Element,
    *,
    table_id: str,
    table_label: str | None = None,
    caption: str | None = None,
) -> ParsedTable:
    headers = get_headers(table)
    mode, contrast_col, xyz_groups = classify_table(table, headers=headers)
    n_cols = infer_n_cols(table, headers)

    if not xyz_groups:
        xyz_groups = (
            score_xyz_groups(headers, find_xyz_column_groups(headers))
            if headers
            else []
        )
    if not xyz_groups:
        xyz_groups = _guess_xyz_groups_from_body(table, n_cols)

    # No coordinate columns → skip peak extraction (empty blocks)
    if not xyz_groups:
        return ParsedTable(
            table_id=table_id,
            table_label=table_label,
            caption=caption,
            mode=mode,
            comparison_col=contrast_col,
            xyz_groups=[],
            coordinate_space=detect_coordinate_space(
                caption, table_label, " ".join(headers)
            ),
            blocks=[],
            row_trace=[],
        )

    coordinate_space = detect_coordinate_space(
        caption, table_label, " ".join(headers)
    )

    group_labels = [xyz_group_stem(headers, g) for g in xyz_groups]

    blocks: list[LeafBlock] = []
    row_trace: list[dict[str, Any]] = []
    outer_label: str | None = None
    inner_label: str | None = None
    current_coords: list[tuple[float, float, float]] = []
    current_key: tuple[str | None, str | None] | None = None
    last_was_section = False
    nested_banner_mode = mode == TableMode.TWO_LEVEL and contrast_col is None

    def flush() -> None:
        nonlocal current_coords, current_key
        if current_key is None:
            current_coords = []
            return
        outer, inner = current_key
        if not current_coords:
            current_key = None
            return
        bid = _block_id(mode, outer, inner)
        for existing in blocks:
            if existing.block_id == bid:
                existing.coordinates.extend(current_coords)
                current_coords = []
                current_key = None
                return
        blocks.append(
            LeafBlock(
                block_id=bid,
                labels=BlockLabels(outer=outer, inner=inner),
                coordinates=list(current_coords),
            )
        )
        current_coords = []
        current_key = None

    def set_key(key: tuple[str | None, str | None]) -> None:
        nonlocal current_key
        if key[0] is None and key[1] is None and mode != TableMode.SINGLE_CONTRAST:
            return
        if mode == TableMode.CONTRAST_SPANS_ROW and key[1] is None:
            return
        if mode == TableMode.CONTRAST_SPANS_COL and key[0] is None:
            return
        if mode == TableMode.TWO_LEVEL and (key[0] is None or key[1] is None):
            return
        if mode == TableMode.HEADERS_CONTRAST and key[0] is None and key[1] is None:
            return

        if current_key is None:
            current_key = key
        elif current_key != key:
            flush()
            current_key = key

    def ensure_block() -> None:
        if mode == TableMode.SINGLE_CONTRAST:
            set_key((None, None))
        elif mode == TableMode.CONTRAST_SPANS_COL:
            set_key((outer_label, None))
        elif mode == TableMode.CONTRAST_SPANS_ROW:
            set_key((None, inner_label))
        elif mode == TableMode.HEADERS_CONTRAST:
            return  # handled per xyz group
        else:
            set_key((outer_label, inner_label))

    def handle_section(label: str) -> None:
        nonlocal outer_label, inner_label, last_was_section
        flush()
        if nested_banner_mode:
            if last_was_section:
                inner_label = label
            elif outer_label is not None and looks_like_inner_section(label):
                inner_label = label
            else:
                outer_label = label
                inner_label = None
        else:
            outer_label = label
            inner_label = None
        last_was_section = True

    def append_peaks(peaks: list[tuple[float, float, float]]) -> None:
        nonlocal current_coords, current_key
        if not peaks:
            return
        ensure_block()
        if current_key is not None or mode == TableMode.SINGLE_CONTRAST:
            if mode == TableMode.SINGLE_CONTRAST and current_key is None:
                current_key = (None, None)
            current_coords.extend(peaks)

    def append_header_group_peaks(cells: list[str]) -> list[tuple[float, float, float]]:
        """One leaf per xyz group (contrast × optional field strength)."""
        nonlocal current_coords, current_key
        found: list[tuple[float, float, float]] = []
        for group, stem in zip(xyz_groups, group_labels):
            peak = extract_xyz_from_cells(cells, group)
            if peak is None:
                continue
            found.append(peak)
            field, contrast = split_header_leaf_label(stem)
            set_key((field, contrast))
            if current_key is not None:
                current_coords.append(peak)
        return found

    # Use expanded grid so rowspan contrast labels appear on every covered row
    grid = expand_tbody_grid(table, n_cols)
    tbody = table.find(".//tbody")
    body_rows = tbody.findall("./tr") if tbody is not None else []

    for row_idx, tr in enumerate(body_rows):
        if is_note_banner_row(tr, n_cols):
            row_trace.append(
                {
                    "row": row_idx,
                    "type": "note",
                    "outer": outer_label,
                    "inner": inner_label,
                }
            )
            continue

        if is_section_row(tr, n_cols):
            label = cell_text(tr.find("./td"))
            handle_section(label)
            row_trace.append(
                {
                    "row": row_idx,
                    "type": "section",
                    "outer": outer_label,
                    "inner": inner_label,
                }
            )
            continue

        if row_idx < len(grid):
            cells = list(grid[row_idx])
        else:
            cells = [cell_text(td) for td in tr.findall("./td")]

        if not any(cells):
            continue

        last_was_section = False

        if (
            mode in (TableMode.CONTRAST_SPANS_ROW, TableMode.TWO_LEVEL)
            and contrast_col is not None
            and contrast_col < len(cells)
        ):
            comp = cells[contrast_col]
            if comp and comp != inner_label:
                flush()
                inner_label = comp

        if mode == TableMode.HEADERS_CONTRAST:
            peaks = append_header_group_peaks(cells)
        elif (
            mode == TableMode.CONTRAST_SPANS_ROW
            and len(xyz_groups) > 1
            and len({s for s in group_labels if s}) >= 2
        ):
            # Row contrast × header group (e.g. 1.5 T / 3 T)
            peaks = []
            for group, stem in zip(xyz_groups, group_labels):
                peak = extract_xyz_from_cells(cells, group)
                if peak is None:
                    continue
                peaks.append(peak)
                field, rest = split_header_leaf_label(stem)
                outer = field or stem
                set_key((outer, inner_label))
                if current_key is not None:
                    current_coords.append(peak)
        else:
            peaks = extract_all_xyz_from_cells(cells, xyz_groups, n_cols=n_cols)
            if peaks:
                append_peaks(peaks)

        row_trace.append(
            {
                "row": row_idx,
                "type": "data",
                "outer": outer_label,
                "inner": inner_label,
                "xyz": peaks,
                "n_cells": len(cells),
            }
        )

    flush()

    if mode == TableMode.SINGLE_CONTRAST and not blocks and current_coords:
        blocks.append(
            LeafBlock(
                block_id="default",
                labels=BlockLabels(),
                coordinates=list(current_coords),
            )
        )

    return ParsedTable(
        table_id=table_id,
        table_label=table_label,
        caption=caption,
        mode=mode,
        comparison_col=contrast_col,
        xyz_groups=list(xyz_groups),
        coordinate_space=coordinate_space,
        blocks=blocks,
        row_trace=row_trace,
    )


def load_extracted_tables(tables_xml_path: Path | str) -> list[etree._Element]:
    tree = etree.parse(str(tables_xml_path))
    return list(tree.iterfind(".//extracted-table"))


def parse_tables_xml(tables_xml_path: Path | str) -> list[ParsedTable]:
    results: list[ParsedTable] = []
    for extracted in load_extracted_tables(tables_xml_path):
        table_id = extracted.findtext("table-id") or ""
        table_label = extracted.findtext("table-label")
        caption = extracted.findtext("table-caption")
        table = extracted.find(".//original-table//{*}table")
        if table is None:
            table = extracted.find(".//transformed-table//{*}table")
        if table is None:
            continue
        results.append(
            parse_table_element(
                table,
                table_id=table_id,
                table_label=table_label,
                caption=caption,
            )
        )
    return results


def parse_table_by_id(
    tables_xml_path: Path | str, table_id: str
) -> ParsedTable | None:
    for parsed in parse_tables_xml(tables_xml_path):
        if parsed.table_id == table_id:
            return parsed
    return None
