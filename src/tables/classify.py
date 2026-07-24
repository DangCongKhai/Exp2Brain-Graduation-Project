"""Structural table mode classification from JATS/HTML table XML."""

from __future__ import annotations

import re

from lxml import etree

from src.schemas import TableMode
from src.tables.coords import (
    find_comparison_column,
    find_xyz_column_groups,
    normalize_text,
    score_xyz_groups,
)


def cell_text(el: etree._Element) -> str:
    return normalize_text("".join(el.itertext()))


def expand_thead_headers(table: etree._Element) -> list[str]:
    """Expand multi-row thead (colspan + rowspan) into flat leaf column labels."""
    thead = table.find(".//thead")
    if thead is None:
        return []

    rows = thead.findall("./tr")
    if not rows:
        return []

    # First pass: estimate width from explicit colspans (ignoring rowspan holes)
    max_cols = 0
    parsed: list[list[tuple[str, int, int]]] = []
    for tr in rows:
        cells: list[tuple[str, int, int]] = []
        for cell in tr.xpath("./th|./td"):
            text = cell_text(cell)
            colspan = int(cell.get("colspan") or 1)
            rowspan = int(cell.get("rowspan") or 1)
            cells.append((text, colspan, rowspan))
        max_cols = max(max_cols, sum(c[1] for c in cells))
        parsed.append(cells)

    if max_cols == 0:
        return []

    # occupancy[r][c] = True if covered by a rowspan from above
    n_rows = len(parsed)
    # May need more columns once rowspans shift placement
    grid: list[list[str]] = [["" for _ in range(max_cols)] for _ in range(n_rows)]
    occupied: list[list[bool]] = [
        [False for _ in range(max_cols)] for _ in range(n_rows)
    ]

    def ensure_cols(width: int) -> None:
        nonlocal max_cols
        if width <= max_cols:
            return
        for r in range(n_rows):
            grid[r].extend([""] * (width - max_cols))
            occupied[r].extend([False] * (width - max_cols))
        max_cols = width

    for r, cells in enumerate(parsed):
        col = 0
        for text, colspan, rowspan in cells:
            while col < max_cols and occupied[r][col]:
                col += 1
            ensure_cols(col + colspan)
            for dc in range(colspan):
                c = col + dc
                grid[r][c] = text
                for dr in range(rowspan):
                    rr = r + dr
                    if rr < n_rows:
                        ensure_cols(c + 1)
                        occupied[rr][c] = True
            # Mark current cell occupied so next cell advances
            for dc in range(colspan):
                occupied[r][col + dc] = True
            col += colspan

    headers: list[str] = []
    for c in range(max_cols):
        parts = [grid[r][c] for r in range(n_rows) if grid[r][c]]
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


def has_nested_section_rows(table: etree._Element, n_cols: int) -> bool:
    """True if two section/banner rows appear with no data row between them."""
    tbody = table.find(".//tbody")
    if tbody is None:
        return False
    prev_section = False
    for tr in tbody.findall("./tr"):
        if is_section_row(tr, n_cols):
            if prev_section:
                return True
            prev_section = True
        else:
            tds = tr.findall("./td")
            # Ignore empty spacer rows
            if tds and any(cell_text(td) for td in tds):
                prev_section = False
    return False


_CONTRAST_LIKE = re.compile(
    r"(?:>|≥|<=|≥|vs\.?|versus|\bminus\b|\bcontrasted\b)", re.I
)
_SUBSECTION_LIKE = re.compile(r"^\(\s*([ivxlcdm]+|\d+)\s*\)", re.I)


def looks_like_contrast_label(text: str) -> bool:
    """Heuristic: task contrast labels usually contain a comparison operator."""
    return bool(_CONTRAST_LIKE.search(normalize_text(text)))


def looks_like_inner_section(text: str) -> bool:
    """Inner banner under a group: contrast operators or (i)/(ii) subsections."""
    t = normalize_text(text)
    if looks_like_contrast_label(t):
        return True
    return bool(_SUBSECTION_LIKE.match(t))


def classify_table(
    table: etree._Element,
    *,
    headers: list[str] | None = None,
) -> tuple[TableMode, int | None, list[tuple[int, int, int]]]:
    """Classify table mode and return all detected xyz column groups."""
    headers = headers if headers is not None else get_headers(table)
    n_cols = infer_n_cols(table, headers)
    comparison_col = find_comparison_column(headers) if headers else None
    xyz_groups = find_xyz_column_groups(headers) if headers else []
    xyz_groups = score_xyz_groups(headers, xyz_groups) if headers else xyz_groups
    sections = has_section_rows(table, n_cols)
    nested_sections = has_nested_section_rows(table, n_cols) if sections else False

    if (sections and comparison_col is not None) or nested_sections:
        mode = TableMode.MULTI_LEVEL
    elif comparison_col is not None:
        mode = TableMode.COMPARISON_CARRY_FORWARD
    elif sections:
        mode = TableMode.SECTION_ROWS_ONLY
    else:
        mode = TableMode.SINGLE_CONTRAST

    return mode, comparison_col, xyz_groups
