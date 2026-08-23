"""Structural table mode classification from JATS/HTML table XML."""

from __future__ import annotations

import re

from lxml import etree

from src.schemas import TableMode
from src.tables.coords import (
    find_comparison_column,
    find_xyz_column_groups,
    header_group_looks_like_contrast,
    looks_like_leading_omission,
    normalize_text,
    score_xyz_groups,
    xyz_group_stem,
)


def cell_text(element: etree._Element | None) -> str:
    if element is None:
        return ""
    return normalize_text("".join(element.itertext()))


def expand_thead_headers(table_element: etree._Element) -> list[str]:
    """Expand multi-row thead (colspan + rowspan) into flat leaf column labels."""
    thead = table_element.find(".//thead")
    if thead is None:
        return []

    rows = thead.findall("./tr")
    if not rows:
        return []

    # First pass: estimate width from explicit colspans (ignoring rowspan holes)
    max_cols = 0
    parsed: list[list[tuple[str, int, int]]] = []
    for table_row in rows:
        cells: list[tuple[str, int, int]] = []
        for cell in table_row.xpath("./th|./td"):
            text = cell_text(cell)
            colspan = int(cell.get("colspan") or 1)
            rowspan = int(cell.get("rowspan") or 1)
            cells.append((text, colspan, rowspan))
        max_cols = max(max_cols, sum(colspan for _, colspan, _ in cells))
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
        for row_index in range(n_rows):
            grid[row_index].extend([""] * (width - max_cols))
            occupied[row_index].extend([False] * (width - max_cols))
        max_cols = width

    for row_index, cells in enumerate(parsed):
        column_index = 0
        for text, colspan, rowspan in cells:
            while column_index < max_cols and occupied[row_index][column_index]:
                column_index += 1
            ensure_cols(column_index + colspan)
            for column_delta in range(colspan):
                absolute_column = column_index + column_delta
                grid[row_index][absolute_column] = text
                for row_delta in range(rowspan):
                    absolute_row = row_index + row_delta
                    if absolute_row < n_rows:
                        ensure_cols(absolute_column + 1)
                        occupied[absolute_row][absolute_column] = True
            for column_delta in range(colspan):
                occupied[row_index][column_index + column_delta] = True
            column_index += colspan

    headers: list[str] = []
    for column_index in range(max_cols):
        parts = [
            grid[row_index][column_index]
            for row_index in range(n_rows)
            if grid[row_index][column_index]
        ]
        deduped: list[str] = []
        for part in parts:
            if not deduped or deduped[-1] != part:
                deduped.append(part)
        headers.append(" ".join(deduped).strip())
    return headers


def get_headers(table_element: etree._Element) -> list[str]:
    headers = expand_thead_headers(table_element)
    if headers:
        return headers
    tbody = table_element.find(".//tbody")
    if tbody is not None:
        first = tbody.find("./tr")
        if first is not None:
            cells = first.xpath("./th|./td")
            texts = [cell_text(cell) for cell in cells]
            if texts and all(
                not _looks_numeric(text) for text in texts[: min(3, len(texts))]
            ):
                return texts
    return headers


def _looks_numeric(text: str) -> bool:
    return bool(re.match(r"^[-+]?\d+(\.\d+)?$", text.replace(" ", "")))


def _looks_numeric_or_ns(text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return True
    if normalized.lower() in {"n.s.", "ns", "n/a", "na", "-", "—"}:
        return True
    return _looks_numeric(normalized) or bool(
        re.match(r"^[-+]?\d+(\.\d+)?\s*\([^)]*\)$", normalized)
    )


def infer_n_cols(table_element: etree._Element, headers: list[str]) -> int:
    if headers:
        return len(headers)
    max_cols = 0
    for table_row in table_element.findall(".//tbody//tr"):
        tds = table_row.findall("./td")
        if len(tds) == 1:
            colspan = int(tds[0].get("colspan") or 1)
            max_cols = max(max_cols, colspan)
        else:
            max_cols = max(max_cols, len(tds))
    return max_cols or 1


def is_section_row(table_row: etree._Element, n_cols: int) -> bool:
    """True for a full-width banner row (contrast_spans_col signal)."""
    tds = table_row.findall("./td")
    if not tds:
        return False
    if len(tds) == 1:
        colspan = int(tds[0].get("colspan") or 1)
        text = cell_text(tds[0])
        if not text:
            return False
        if looks_like_note_section(text):
            return False
        if looks_like_non_contrast_banner(text):
            return False
        if colspan >= max(n_cols - 1, 1) or (n_cols >= 4 and colspan >= n_cols - 1):
            return True
        if colspan >= 6:
            return True
    return False


def is_note_banner_row(table_row: etree._Element, n_cols: int) -> bool:
    """Full-width row that only states absence of results (not a contrast)."""
    tds = table_row.findall("./td")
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


def has_section_rows(table_element: etree._Element, n_cols: int) -> bool:
    tbody = table_element.find(".//tbody")
    if tbody is None:
        return False
    return any(is_section_row(table_row, n_cols) for table_row in tbody.findall("./tr"))


def has_nested_section_rows(table_element: etree._Element, n_cols: int) -> bool:
    """True if two real section banners appear with no data row between them.

    Abbreviation banners like '(SF-W>AF-W)' do not count as nesting triggers as they are abbreviations of the contrast labels.
    """
    tbody = table_element.find(".//tbody")
    if tbody is None:
        return False
    prev_section = False
    for table_row in tbody.findall("./tr"):
        if is_section_row(table_row, n_cols):
            label = cell_text(table_row.find("./td"))
            if looks_like_abbreviation_section(label):
                continue
            # Only nest when the second consecutive banner is an inner contrast
            # / (i)(ii) subsection — not two peer group banners.
            if prev_section and looks_like_inner_section(label):
                return True
            prev_section = True
        else:
            tds = table_row.findall("./td")
            if tds and any(cell_text(td) for td in tds):
                if is_note_banner_row(table_row, n_cols):
                    prev_section = False
                    continue
                prev_section = False
    return False


_CONTRAST_LIKE = re.compile(
    r"(?:>|<|≥|≤|>=|<=|vs\.?|versus|\bminus\b|\bcontrasted\b)", re.I
)
_SUBSECTION_LIKE = re.compile(r"^\(\s*([ivxlcdm]+|\d+)\s*\)", re.I)
# Whole banner is a short parenthetical alias, e.g. "(SF-W>AF-W)"
_ABBREV_SECTION = re.compile(r"^\([^)]{1,40}\)$")
_PARTICIPANT_BANNER = re.compile(
    r"(?i)^\(?\s*(participant|subject|patient|sub)\s*[:.]?\s*\d+"
)
_LOBE_BANNER = re.compile(
    r"(?i)^\(?\s*(frontal|parietal|temporal|occipital|limbic|"
    r"cerebellum|subcortical)\s*\)?$"
)
_NETWORK_BANNER = re.compile(
    r"(?i)\b("
    r"networks?|admn|ipdmn|spdmn|lvcen|rvcen|"
    r"default[\s-]*mode|salience\s+network|central\s+executive"
    r")\b"
)
_EMBEDDED_CONTRAST = re.compile(
    r"(?i)^(.+?\s*(?:>|<|≥|≤|>=|<=|vs\.?|versus|\bminus\b)\s*\S+)"
    r"(?:\s+(.+))?$"
)
_ANATOMY_IN_CELL = re.compile(
    r"(?i)\b(gyrus|cortex|lobe|precuneus|cuneus|insula|putamen|"
    r"caudate|thalamus|cerebellum|hippocampus|amygdala|sulcus|"
    r"temporal|frontal|parietal|occipital|cingulate)\b"
)


_LETTERED_PEER_PREFIX = re.compile(r"^\(\s*[a-h]\s*\)\s*", re.I)


def strip_lettered_peer_prefix(text: str) -> str:
    """Drop '(a)' / '(b)' peer markers; keep roman '(i)' subsection labels."""
    return _LETTERED_PEER_PREFIX.sub("", normalize_text(text)).strip()


def looks_like_contrast_label(text: str) -> bool:
    """Heuristic: task contrast labels usually contain a comparison operator."""
    return bool(_CONTRAST_LIKE.search(normalize_text(text)))


def looks_like_non_contrast_banner(text: str) -> bool:
    """True for network / participant / lobe banners that are not contrast labels."""
    t = normalize_text(text)
    if not t:
        return False
    if looks_like_abbreviation_section(t) or looks_like_inner_section(t):
        return False
    if _PARTICIPANT_BANNER.search(t) or _LOBE_BANNER.match(t):
        return True
    return bool(_NETWORK_BANNER.search(t))


def extract_cell_contrast_label(text: str) -> str | None:
    """Contrast prefix in a mixed anatomy cell, or None if the cell is not a contrast.

    Args:
        text (str): Body cell, often a contrast plus a region name.

    Returns:
        str | None: Contrast label to carry forward, or None to keep the previous label.
    """
    t = normalize_text(text)
    if not t:
        return None
    if looks_like_contrast_label(t):
        matched = _EMBEDDED_CONTRAST.match(t)
        if matched is None:
            return t
        return normalize_text(matched.group(1))
    if _ANATOMY_IN_CELL.search(t):
        return None
    return t


def looks_like_abbreviation_section(text: str) -> bool:
    """True for alias banners like '(SF-W>AF-W)' after a long contrast title."""
    t = normalize_text(text)
    if not t or not _ABBREV_SECTION.match(t):
        return False
    # Roman/numeric subsection markers are handled as real inners, not aliases
    if _SUBSECTION_LIKE.match(t):
        return False
    return True


def looks_like_inner_section(text: str) -> bool:
    """Inner banner under a group: contrast operators or (i)/(ii) subsections."""
    t = normalize_text(text)
    if looks_like_abbreviation_section(t):
        return False
    if looks_like_contrast_label(t):
        return True
    return bool(_SUBSECTION_LIKE.match(t))


def expand_tbody_grid(
    table_element: etree._Element, n_cols: int
) -> list[list[str]]:
    """Expand tbody rowspan/colspan into a dense text grid (one list per row).

    Short continuation rows (missing leading Region) are left-padded so column
    indices stay aligned with the header.
    """
    tbody = table_element.find(".//tbody")
    if tbody is None:
        return []

    rows = tbody.findall("./tr")
    if not rows:
        return []

    width = max(n_cols, 1)
    n_rows = len(rows)
    grid: list[list[str]] = [["" for _ in range(width)] for _ in range(n_rows)]
    occupied: list[list[bool]] = [
        [False for _ in range(width)] for _ in range(n_rows)
    ]

    def ensure_cols(target_width: int) -> None:
        nonlocal width
        if target_width <= width:
            return
        for row_index in range(n_rows):
            grid[row_index].extend([""] * (target_width - width))
            occupied[row_index].extend([False] * (target_width - width))
        width = target_width

    for row_index, table_row in enumerate(rows):
        raw_cells: list[tuple[str, int, int]] = []
        for cell in table_row.xpath("./td|./th"):
            raw_cells.append(
                (
                    cell_text(cell),
                    int(cell.get("colspan") or 1),
                    int(cell.get("rowspan") or 1),
                )
            )

        column_index = 0
        while column_index < width and occupied[row_index][column_index]:
            column_index += 1

        # Left-pad omitted Region only when the first cell looks like Side/numeric
        span_sum = sum(colspan for _, colspan, _ in raw_cells)
        if (
            column_index == 0
            and raw_cells
            and span_sum < width
            and not occupied[row_index][0]
            and looks_like_leading_omission(raw_cells[0][0])
        ):
            pad = width - span_sum
            raw_cells = [("", 1, 1)] * pad + raw_cells

        for text, colspan, rowspan in raw_cells:
            while column_index < width and occupied[row_index][column_index]:
                column_index += 1
            ensure_cols(column_index + colspan)
            for column_delta in range(colspan):
                absolute_column = column_index + column_delta
                for row_delta in range(rowspan):
                    absolute_row = row_index + row_delta
                    if absolute_row >= n_rows:
                        break
                    ensure_cols(absolute_column + 1)
                    grid[absolute_row][absolute_column] = text
                    occupied[absolute_row][absolute_column] = True
            column_index += colspan

    return grid


def find_rowspan_contrast_column(
    table_element: etree._Element,
    n_cols: int,
    headers: list[str] | None = None,
) -> int | None:
    """Column whose cells use rowspan to label multiple data rows as one contrast.

    Prefers non-numeric, contrast-like labels. Ignores cluster-size style
    numeric rowspans. Header keywords (Contrast/Protocols/…) are a boost only.
    """
    tbody = table_element.find(".//tbody")
    if tbody is None:
        return None

    rows = tbody.findall("./tr")
    if not rows:
        return None

    width = max(n_cols, 1)
    n_rows = len(rows)
    occupied = [[False] * width for _ in range(n_rows)]
    scores = [0.0] * width

    for row_index, table_row in enumerate(rows):
        column_index = 0
        for cell in table_row.xpath("./td|./th"):
            while column_index < width and occupied[row_index][column_index]:
                column_index += 1
            text = cell_text(cell)
            colspan = int(cell.get("colspan") or 1)
            rowspan = int(cell.get("rowspan") or 1)
            if column_index + colspan > width:
                extra = column_index + colspan - width
                width += extra
                for occupied_row in occupied:
                    occupied_row.extend([False] * extra)
                scores.extend([0.0] * extra)
            if rowspan >= 2 and text and not _looks_numeric_or_ns(text):
                # Only score contrast-like labels; ignore anatomy rowspans
                if looks_like_contrast_label(text):
                    scores[column_index] += 2.0 * rowspan
                elif headers and column_index < len(headers) and find_comparison_column(
                    [headers[column_index]]
                ) == 0:
                    # Header says Contrast/Protocols — accept non-operator labels
                    scores[column_index] += 1.5 * rowspan
            for column_delta in range(colspan):
                for row_delta in range(rowspan):
                    absolute_row = row_index + row_delta
                    if absolute_row < n_rows and column_index + column_delta < width:
                        occupied[absolute_row][column_index + column_delta] = True
            column_index += colspan

    if headers:
        for column_index, header in enumerate(headers):
            if column_index < len(scores) and find_comparison_column([header]) == 0:
                scores[column_index] += 3.0

    best_column: int | None = None
    best_score = 0.0
    for column_index, score in enumerate(scores):
        if score > best_score:
            best_score = score
            best_column = column_index

    if best_column is not None and best_score >= 2.0:
        return best_column
    return None


def find_contrast_span_column(
    table_element: etree._Element,
    n_cols: int,
    headers: list[str] | None = None,
) -> int | None:
    """Column index for contrast_spans_row: rowspan first, else header keyword."""
    rowspan_column = find_rowspan_contrast_column(table_element, n_cols, headers=headers)
    if rowspan_column is not None:
        return rowspan_column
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
    stems = [xyz_group_stem(headers, group) for group in xyz_groups]
    stems = [stem for stem in stems if stem]
    if len(set(stems)) < 2:
        return False
    contrastish = sum(1 for stem in stems if header_group_looks_like_contrast(stem))
    return contrastish >= 2


def classify_table(
    table_element: etree._Element,
    *,
    headers: list[str] | None = None,
) -> tuple[TableMode, int | None, list[tuple[int, int, int]]]:
    """Classify table mode and return (mode, contrast_col, xyz_groups)."""
    headers = headers if headers is not None else get_headers(table_element)
    n_cols = infer_n_cols(table_element, headers)
    xyz_groups = find_xyz_column_groups(headers) if headers else []
    xyz_groups = score_xyz_groups(headers, xyz_groups) if headers else xyz_groups

    sections = has_section_rows(table_element, n_cols)
    nested_sections = has_nested_section_rows(table_element, n_cols) if sections else False
    contrast_col = find_contrast_span_column(table_element, n_cols, headers=headers)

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
