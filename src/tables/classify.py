"""Structural table mode classification from JATS/HTML table XML."""

from __future__ import annotations

import re

from lxml import etree

from src.schemas import TableMode
from src.tables.coords import (
    find_comparison_column,
    find_xyz_column_groups,
    header_group_looks_like_contrast,
    normalize_text,
    score_xyz_groups,
    xyz_group_stem,
)


def cell_text(el: etree._Element | None) -> str:
    if el is None:
        return ""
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

    n_rows = len(parsed)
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


def _looks_numeric_or_ns(text: str) -> bool:
    t = normalize_text(text)
    if not t:
        return True
    if t.lower() in {"n.s.", "ns", "n/a", "na", "-", "—"}:
        return True
    return _looks_numeric(t) or bool(
        re.match(r"^[-+]?\d+(\.\d+)?\s*\([^)]*\)$", t)
    )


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
    """True for a full-width banner row (contrast_spans_col signal)."""
    tds = tr.findall("./td")
    if not tds:
        return False
    if len(tds) == 1:
        colspan = int(tds[0].get("colspan") or 1)
        text = cell_text(tds[0])
        if not text:
            return False
        if looks_like_note_section(text):
            return False
        if colspan >= max(n_cols - 1, 1) or (n_cols >= 4 and colspan >= n_cols - 1):
            return True
        if colspan >= 6:
            return True
    return False


def is_note_banner_row(tr: etree._Element, n_cols: int) -> bool:
    """Full-width row that only states absence of results (not a contrast)."""
    tds = tr.findall("./td")
    if len(tds) != 1:
        return False
    colspan = int(tds[0].get("colspan") or 1)
    text = cell_text(tds[0])
    if not text or not looks_like_note_section(text):
        return False
    return colspan >= max(n_cols - 1, 1) or colspan >= 6


_NOTE_SECTION = re.compile(
    r"(?i)\b("
    r"no\s+deactivations?\s+found"
    r"|no\s+activations?\s+found"
    r"|no\s+significant"
    r"|none\s+found"
    r"|not\s+significant"
    r"|n\.?\s*s\.?"
    r"|no\s+clusters?\s+found"
    r"|no\s+peaks?\s+found"
    r"|nothing\s+found"
    r"|no\s+results?"
    r")\b"
)


def looks_like_note_section(text: str) -> bool:
    """True for prose notes like 'No deactivations found…'."""
    t = normalize_text(text)
    if not t or t.lower() in {"none", "n/a", "na", "-", "—"}:
        return True
    return bool(_NOTE_SECTION.search(t))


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


def expand_tbody_grid(
    table: etree._Element, n_cols: int
) -> list[list[str]]:
    """Expand tbody rowspan/colspan into a dense text grid (one list per row)."""
    tbody = table.find(".//tbody")
    if tbody is None:
        return []

    rows = tbody.findall("./tr")
    if not rows:
        return []

    # Pre-size: allow growth if colspans push past n_cols
    width = max(n_cols, 1)
    n_rows = len(rows)
    grid: list[list[str]] = [["" for _ in range(width)] for _ in range(n_rows)]
    occupied: list[list[bool]] = [
        [False for _ in range(width)] for _ in range(n_rows)
    ]

    def ensure_cols(w: int) -> None:
        nonlocal width
        if w <= width:
            return
        for r in range(n_rows):
            grid[r].extend([""] * (w - width))
            occupied[r].extend([False] * (w - width))
        width = w

    for r, tr in enumerate(rows):
        col = 0
        for cell in tr.xpath("./td|./th"):
            while col < width and occupied[r][col]:
                col += 1
            text = cell_text(cell)
            colspan = int(cell.get("colspan") or 1)
            rowspan = int(cell.get("rowspan") or 1)
            ensure_cols(col + colspan)
            for dc in range(colspan):
                c = col + dc
                for dr in range(rowspan):
                    rr = r + dr
                    if rr >= n_rows:
                        break
                    ensure_cols(c + 1)
                    if dr == 0:
                        grid[rr][c] = text
                    else:
                        # Carry rowspan label into covered rows
                        grid[rr][c] = text
                    occupied[rr][c] = True
            col += colspan

    return grid


def find_rowspan_contrast_column(
    table: etree._Element,
    n_cols: int,
    headers: list[str] | None = None,
) -> int | None:
    """Column whose cells use rowspan to label multiple data rows as one contrast.

    Prefers non-numeric, contrast-like labels. Ignores cluster-size style
    numeric rowspans. Header keywords (Contrast/Protocols/…) are a boost only.
    """
    tbody = table.find(".//tbody")
    if tbody is None:
        return None

    rows = tbody.findall("./tr")
    if not rows:
        return None

    width = max(n_cols, 1)
    n_rows = len(rows)
    occupied = [[False] * width for _ in range(n_rows)]
    scores = [0.0] * width

    for r, tr in enumerate(rows):
        col = 0
        for cell in tr.xpath("./td|./th"):
            while col < width and occupied[r][col]:
                col += 1
            text = cell_text(cell)
            colspan = int(cell.get("colspan") or 1)
            rowspan = int(cell.get("rowspan") or 1)
            if col + colspan > width:
                extra = col + colspan - width
                width += extra
                for row in occupied:
                    row.extend([False] * extra)
                scores.extend([0.0] * extra)
            if rowspan >= 2 and text and not _looks_numeric_or_ns(text):
                # Only score contrast-like labels; ignore anatomy rowspans
                if looks_like_contrast_label(text):
                    scores[col] += 2.0 * rowspan
                elif headers and col < len(headers) and find_comparison_column(
                    [headers[col]]
                ) == 0:
                    # Header says Contrast/Protocols — accept non-operator labels
                    scores[col] += 1.5 * rowspan
            for dc in range(colspan):
                for dr in range(rowspan):
                    rr = r + dr
                    if rr < n_rows and col + dc < width:
                        occupied[rr][col + dc] = True
            col += colspan

    if headers:
        for i, h in enumerate(headers):
            if i < len(scores) and find_comparison_column([h]) == 0:
                scores[i] += 3.0

    best_i = None
    best_score = 0.0
    for i, s in enumerate(scores):
        if s > best_score:
            best_score = s
            best_i = i

    if best_i is not None and best_score >= 2.0:
        return best_i
    return None


def find_contrast_span_column(
    table: etree._Element,
    n_cols: int,
    headers: list[str] | None = None,
) -> int | None:
    """Column index for contrast_spans_row: rowspan first, else header keyword."""
    rs = find_rowspan_contrast_column(table, n_cols, headers=headers)
    if rs is not None:
        return rs
    if headers:
        return find_comparison_column(headers)
    return None


def is_headers_contrast_layout(
    headers: list[str],
    xyz_groups: list[tuple[int, int, int]],
) -> bool:
    """True when multiple xyz groups carry distinct contrast/condition headers."""
    if len(xyz_groups) < 2 or not headers:
        return False
    stems = [xyz_group_stem(headers, g) for g in xyz_groups]
    stems = [s for s in stems if s]
    if len(set(stems)) < 2:
        return False
    contrastish = sum(1 for s in stems if header_group_looks_like_contrast(s))
    return contrastish >= 2


def classify_table(
    table: etree._Element,
    *,
    headers: list[str] | None = None,
) -> tuple[TableMode, int | None, list[tuple[int, int, int]]]:
    """Classify table mode and return (mode, contrast_col, xyz_groups)."""
    headers = headers if headers is not None else get_headers(table)
    n_cols = infer_n_cols(table, headers)
    xyz_groups = find_xyz_column_groups(headers) if headers else []
    xyz_groups = score_xyz_groups(headers, xyz_groups) if headers else xyz_groups

    sections = has_section_rows(table, n_cols)
    nested_sections = has_nested_section_rows(table, n_cols) if sections else False
    contrast_col = find_contrast_span_column(table, n_cols, headers=headers)

    # Priority (agreed taxonomy):
    # 1. headers_contrast — only when body does not already define leaves
    # 2. two_level — nested banners, or banner + span column
    # 3. contrast_spans_row — rowspan / carry-forward column
    # 4. contrast_spans_col — flat banner rows
    # 5. single_contrast
    headers_contrast = is_headers_contrast_layout(headers, xyz_groups)

    if headers_contrast and not sections and contrast_col is None:
        mode = TableMode.HEADERS_CONTRAST
    elif nested_sections or (sections and contrast_col is not None):
        mode = TableMode.TWO_LEVEL
    elif contrast_col is not None:
        mode = TableMode.CONTRAST_SPANS_ROW
    elif sections:
        mode = TableMode.CONTRAST_SPANS_COL
    else:
        mode = TableMode.SINGLE_CONTRAST

    return mode, contrast_col, xyz_groups
