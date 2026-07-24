"""Structural table mode classification from JATS/HTML table XML."""

from __future__ import annotations

import re

from lxml import etree

from src.schemas import TableMode
from src.tables.coords import (
    find_comparison_column,
    find_xyz_column_groups,
    normalize_text,
    prefer_xyz_group,
)


def cell_text(el: etree._Element) -> str:
    return normalize_text("".join(el.itertext()))


def _find_subheader_start(
    parent_spans: list[tuple[int, int, int]],
    child_width: int,
    max_cols: int,
) -> int:
    """Align a short thead row under a matching parent colspan span.

    parent_spans: list of (start_col, colspan, end_col) from the previous row.
    """
    for start, colspan, _end in parent_spans:
        if colspan == child_width:
            return start
    for start, colspan, _end in parent_spans:
        if colspan > 1 and colspan >= child_width:
            return start
    return max(0, max_cols - child_width)


def expand_thead_headers(table: etree._Element) -> list[str]:
    """Expand multi-row thead (with colspan) into flat leaf column labels."""
    thead = table.find(".//thead")
    if thead is None:
        return []

    rows = thead.findall("./tr")
    if not rows:
        return []

    parsed_rows: list[list[tuple[str, int]]] = []
    max_cols = 0
    for tr in rows:
        cells: list[tuple[str, int]] = []
        for cell in tr.xpath("./th|./td"):
            text = cell_text(cell)
            colspan = int(cell.get("colspan") or 1)
            cells.append((text, colspan))
        width = sum(c[1] for c in cells)
        max_cols = max(max_cols, width)
        parsed_rows.append(cells)

    if max_cols == 0:
        return []

    levels: list[list[str]] = []
    prev_spans: list[tuple[int, int, int]] = []

    for cells in parsed_rows:
        level = [""] * max_cols
        row_width = sum(c[1] for c in cells)
        col = 0 if row_width >= max_cols else _find_subheader_start(
            prev_spans, row_width, max_cols
        )
        spans: list[tuple[int, int, int]] = []
        for text, colspan in cells:
            for offset in range(colspan):
                if col + offset < max_cols:
                    level[col + offset] = text
            spans.append((col, colspan, col + colspan))
            col += colspan
        levels.append(level)
        prev_spans = spans

    headers: list[str] = []
    for c in range(max_cols):
        parts = [levels[r][c] for r in range(len(levels)) if levels[r][c]]
        deduped: list[str] = []
        for p in parts:
            if not deduped or deduped[-1] != p:
                deduped.append(p)
        headers.append(" ".join(deduped).strip())
    return headers


def get_headers(table: etree._Element) -> list[str]:
    headers = expand_thead_headers(table)
    if headers:
        return headers
    # Fallback: first body row if it looks like headers
    tbody = table.find(".//tbody")
    if tbody is not None:
        first = tbody.find("./tr")
        if first is not None:
            cells = first.xpath("./th|./td")
            texts = [cell_text(c) for c in cells]
            if texts and all(not _looks_numeric(t) for t in texts[: min(3, len(texts))]):
                return texts
    return headers


def _looks_numeric(text: str) -> bool:
    return bool(re.match(r"^[-+]?\d+(\.\d+)?$", text.replace(" ", "")))


def infer_n_cols(table: etree._Element, headers: list[str]) -> int:
    if headers:
        return len(headers)
    max_cols = 0
    for tr in table.findall(".//tbody//tr"):
        tds = tr.findall("./td")
        if len(tds) == 1:
            colspan = int(tds[0].get("colspan") or 1)
            max_cols = max(max_cols, colspan)
        else:
            max_cols = max(max_cols, len(tds))
    return max_cols or 1


def is_section_row(tr: etree._Element, n_cols: int) -> bool:
    tds = tr.findall("./td")
    if not tds:
        return False
    if len(tds) == 1:
        colspan = int(tds[0].get("colspan") or 1)
        text = cell_text(tds[0])
        if not text:
            return False
        if colspan >= max(n_cols - 1, 1) or (n_cols >= 4 and colspan >= n_cols - 1):
            return True
        if colspan >= 6:
            return True
    return False


def has_section_rows(table: etree._Element, n_cols: int) -> bool:
    tbody = table.find(".//tbody")
    if tbody is None:
        return False
    return any(is_section_row(tr, n_cols) for tr in tbody.findall("./tr"))


def classify_table(
    table: etree._Element,
    *,
    headers: list[str] | None = None,
) -> tuple[TableMode, int | None, tuple[int, int, int] | None]:
    headers = headers if headers is not None else get_headers(table)
    n_cols = infer_n_cols(table, headers)
    comparison_col = find_comparison_column(headers) if headers else None
    xyz_groups = find_xyz_column_groups(headers) if headers else []
    xyz_cols = prefer_xyz_group(headers, xyz_groups) if headers else None
    sections = has_section_rows(table, n_cols)

    if sections and comparison_col is not None:
        mode = TableMode.MULTI_LEVEL
    elif comparison_col is not None:
        mode = TableMode.COMPARISON_CARRY_FORWARD
    elif sections:
        mode = TableMode.SECTION_ROWS_ONLY
    else:
        mode = TableMode.SINGLE_CONTRAST

    return mode, comparison_col, xyz_cols
