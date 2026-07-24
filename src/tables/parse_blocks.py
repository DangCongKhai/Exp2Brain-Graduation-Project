"""Leaf-block state machine over original-table XML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lxml import etree

from src.schemas import BlockLabels, LeafBlock, ParsedTable, TableMode
from src.tables.classify import (
    cell_text,
    classify_table,
    get_headers,
    infer_n_cols,
    is_section_row,
)
from src.tables.coords import (
    detect_coordinate_space,
    extract_xyz_from_cells,
    find_xyz_column_groups,
    normalize_text,
    prefer_xyz_group,
    slugify,
    split_xyz_triplet,
)


def _block_id(mode: TableMode, outer: str | None, inner: str | None) -> str:
    if mode == TableMode.MULTI_LEVEL:
        return slugify(f"{outer or 'section'}__{inner or 'contrast'}")
    if mode == TableMode.COMPARISON_CARRY_FORWARD:
        return slugify(inner)
    if mode == TableMode.SECTION_ROWS_ONLY:
        return slugify(outer)
    return "default"


def _guess_xyz_from_body(
    table: etree._Element, n_cols: int
) -> tuple[int, int, int] | None:
    """Fallback: find columns that look like numeric x,y,z across body rows."""
    from src.tables.coords import to_float

    tbody = table.find(".//tbody")
    if tbody is None:
        return None

    # Prefer a single-cell x,y,z triplet column
    for tr in tbody.findall("./tr"):
        tds = tr.findall("./td")
        for i, td in enumerate(tds):
            if split_xyz_triplet(cell_text(td)):
                return (i, i, i)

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
        return (best_i, best_i + 1, best_i + 2)
    return None


def parse_table_element(
    table: etree._Element,
    *,
    table_id: str,
    table_label: str | None = None,
    caption: str | None = None,
) -> ParsedTable:
    headers = get_headers(table)
    mode, comparison_col, xyz_cols = classify_table(table, headers=headers)
    n_cols = infer_n_cols(table, headers)

    if xyz_cols is None:
        groups = find_xyz_column_groups(headers) if headers else []
        xyz_cols = prefer_xyz_group(headers, groups) if headers else None
        if xyz_cols is None:
            xyz_cols = _guess_xyz_from_body(table, n_cols)

    coordinate_space = detect_coordinate_space(
        caption, table_label, " ".join(headers)
    )

    blocks: list[LeafBlock] = []
    row_trace: list[dict[str, Any]] = []
    outer_label: str | None = None
    inner_label: str | None = None
    current_coords: list[tuple[float, float, float]] = []
    current_key: tuple[str | None, str | None] | None = None

    def flush() -> None:
        nonlocal current_coords, current_key
        if current_key is None:
            current_coords = []
            return
        outer, inner = current_key
        if not current_coords and mode != TableMode.SINGLE_CONTRAST:
            # Keep empty only if we never saw coords; still skip empty flushes
            current_coords = []
            current_key = None
            return
        if not current_coords:
            current_key = None
            return
        bid = _block_id(mode, outer, inner)
        # Merge into existing block with same id if labels restart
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

    def ensure_block() -> None:
        nonlocal current_key
        if mode == TableMode.SINGLE_CONTRAST:
            key = (None, None)
        elif mode == TableMode.SECTION_ROWS_ONLY:
            key = (outer_label, None)
        elif mode == TableMode.COMPARISON_CARRY_FORWARD:
            key = (None, inner_label)
        else:
            key = (outer_label, inner_label)

        if key[0] is None and key[1] is None and mode != TableMode.SINGLE_CONTRAST:
            return
        if mode == TableMode.COMPARISON_CARRY_FORWARD and inner_label is None:
            return
        if mode == TableMode.SECTION_ROWS_ONLY and outer_label is None:
            return
        if mode == TableMode.MULTI_LEVEL and (outer_label is None or inner_label is None):
            return

        if current_key is None:
            current_key = key
        elif current_key != key:
            flush()
            current_key = key

    tbody = table.find(".//tbody")
    body_rows = tbody.findall("./tr") if tbody is not None else []

    for row_idx, tr in enumerate(body_rows):
        if is_section_row(tr, n_cols):
            flush()
            outer_label = cell_text(tr.find("./td"))
            inner_label = None
            row_trace.append(
                {
                    "row": row_idx,
                    "type": "section",
                    "outer": outer_label,
                }
            )
            continue

        tds = tr.findall("./td")
        cells = [cell_text(td) for td in tds]

        if comparison_col is not None and comparison_col < len(cells):
            comp = cells[comparison_col]
            if comp:
                flush()
                inner_label = comp

        xyz = None
        if xyz_cols is not None:
            xyz = extract_xyz_from_cells(cells, xyz_cols)
            # Also try scanning for a triplet cell if separate cols failed
            if xyz is None:
                for cell in cells:
                    xyz = split_xyz_triplet(cell)
                    if xyz:
                        break

        trace = {
            "row": row_idx,
            "type": "data",
            "outer": outer_label,
            "inner": inner_label,
            "xyz": xyz,
            "n_cells": len(cells),
        }
        row_trace.append(trace)

        if xyz is not None:
            ensure_block()
            if current_key is not None or mode == TableMode.SINGLE_CONTRAST:
                if mode == TableMode.SINGLE_CONTRAST and current_key is None:
                    current_key = (None, None)
                current_coords.append(xyz)

    flush()

    # Single-contrast with coords but no blocks yet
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
        comparison_col=comparison_col,
        xyz_cols=xyz_cols,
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
