"""Structural table mode classification from JATS/HTML table XML."""

from __future__ import annotations

import re

from lxml import etree
from pydantic import BaseModel, ConfigDict, Field

from src.schemas import TableMode
from src.tables.coords import (
    HeaderCellDict,
    _COORD_HEAD_NAME,
    _COORD_HEAD_XYZ,
    extract_xyz_candidates_from_header_cells,
    find_comparison_column,
    header_group_looks_like_label,
    header_looks_like_comparison,
    is_coord_header,
    normalize_text,
    select_xyz_groups_from_candidates,
    split_xyz_triplet,
    xyz_group_label_from_header_cells,
    xyz_group_stem,
)
from src.tables.label_patterns import (
    ABBREV_SECTION as _ABBREV_SECTION,
    ANATOMY_IN_CELL as _ANATOMY_IN_CELL,
    CONDITION_VS_REST as _CONDITION_VS_REST,
    CONTRAST_SIDES as _CONTRAST_SIDES,
    LETTERED as _LETTERED,
    LETTERED_PEER_PREFIX as _LETTERED_PEER_PREFIX,
    MAIN_EFFECT as _MAIN_EFFECT,
    MIDLINE as _MIDLINE,
    NETWORK_BANNER as _NETWORK_BANNER,
    PARTICIPANT_BANNER as _PARTICIPANT_BANNER,
    STATISTIC_CELL as _STATISTIC_CELL,
    STATS_CLAUSE as _STATS_CLAUSE,
    SUBSECTION_LIKE as _SUBSECTION_LIKE,
    REST_VS_CONDITION as _REST_VS_CONDITION,
    spaced_condition_contrast,
)


def cell_text(element: etree._Element | None) -> str:
    if element is None:
        return ""
    return normalize_text("".join(element.itertext()))


class TheadExpansion(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Canonical header representation.
    header_cells: list["HeaderCell"]
    # Derived leaf-view headers for labeling/legacy header-text consumers.
    headers_text: list[str]
    max_cols: int


class HeaderCell(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    col_index: int
    col_span: int
    row_span: int
    row_index: int


class TableLayoutAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True)

    headers: list[str]
    n_cols: int
    mode: TableMode
    label_col: int | None
    xyz_groups: list[tuple[int, int, int]] = Field(default_factory=list)
    xyz_group_labels: list[str] = Field(default_factory=list)


def extract_thead_metadata(table_element: etree._Element) -> TheadExpansion:
    """Expand thead once into canonical cells + derived header-text view."""
    header_cells, headers_text, max_cols = _expand_thead(table_element)
    return TheadExpansion(
        header_cells=header_cells,
        headers_text=headers_text,
        max_cols=max_cols,
    )


def expand_thead_headers(table_element: etree._Element) -> list[str]:
    """Return derived per-column header text from canonical header cells."""
    return extract_thead_metadata(table_element).headers_text


def _header_names_coordinates(text: str) -> bool:
    """True when a header names a coordinate block.

    Unlike ``is_coord_header``, a "Maximum Z" inside the name does not
    reject the header. The Z there is the statistic printed beside the
    coordinates, not a split axis leaf.
    """
    normalized = normalize_text(text)
    if not normalized:
        return False
    if _COORD_HEAD_XYZ.search(normalized):
        return True
    return re.search(_COORD_HEAD_NAME, normalized) is not None


def _row_starts_with_xyz(cells: list[tuple[str, int, int]]) -> bool:
    """True when the first three cells are the x, y, and z leaves."""
    if len(cells) < 3:
        return False
    letters: list[str] = []
    for text, colspan, _rowspan in cells[:3]:
        if colspan != 1:
            return False
        match = re.match(
            r"(?i)^([xyz])(?:\s*\([^)]*\))?$",
            normalize_text(text),
        )
        if match is None:
            return False
        letters.append(match.group(1).lower())
    return letters == ["x", "y", "z"]


def _single_coordinate_parent_column(
    header_cells: list[HeaderCell],
    parent_row_index: int,
    child_width: int,
    max_cols: int,
) -> int | None:
    """Column where a short x/y/z header row should start.

    Some tables omit the blank cells in front of x, y, and z, so that
    row would otherwise start at column 0. Shift it only when exactly
    one coordinate header on the row above can hold the whole short row.
    Two such headers is ambiguous, and the row stays at column 0.

    Args:
        header_cells: Header cells already placed on earlier rows.
        parent_row_index: The row directly above the short axis row.
        child_width: Total colspan of the short row.
        max_cols: Current table width.

    Returns:
        The parent column, or None when the row should stay put.
    """
    parents = [
        cell
        for cell in header_cells
        if cell.row_index == parent_row_index
        and cell.col_span >= 3
        and _header_names_coordinates(cell.text)
    ]
    if len(parents) != 1:
        return None
    parent = parents[0]
    if parent.col_index <= 0:
        return None
    if parent.col_index + child_width > max_cols:
        return None
    return parent.col_index


def _expand_thead(
    table_element: etree._Element,
) -> tuple[
    list[HeaderCell],
    list[str],
    int,
]:
    """Return canonical header cells + derived header-text leaf view."""
    thead = table_element.find(".//thead")
    if thead is None:
        return [], [], 0

    rows = thead.findall("./tr")
    if not rows:
        return [], [], 0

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
        return [], [], 0

    n_rows = len(parsed)
    occupied: list[list[bool]] = [[False for _ in range(max_cols)] for _ in range(n_rows)]
    header_cells: list[HeaderCell] = []

    def ensure_cols(width: int) -> None:
        nonlocal max_cols
        if width <= max_cols:
            return
        for row_index in range(n_rows):
            occupied[row_index].extend([False] * (width - max_cols))
        max_cols = width

    for row_index, cells in enumerate(parsed):
        child_width = sum(colspan for _, colspan, _ in cells)
        if (
            row_index > 0
            and child_width < max_cols
            and not any(occupied[row_index])
            and _row_starts_with_xyz(cells)
        ):
            start_column = _single_coordinate_parent_column(
                header_cells,
                row_index - 1,
                child_width,
                max_cols,
            )
            if start_column is not None:
                for occupied_column in range(start_column):
                    occupied[row_index][occupied_column] = True
        column_index = 0
        for text, colspan, rowspan in cells:
            while column_index < max_cols and occupied[row_index][column_index]:
                column_index += 1
            ensure_cols(column_index + colspan)
            header_cells.append(
                HeaderCell(
                    text=text,
                    col_index=column_index,
                    col_span=colspan,
                    row_span=rowspan,
                    row_index=row_index,
                )
            )
            for column_delta in range(colspan):
                absolute_column = column_index + column_delta
                for row_delta in range(rowspan):
                    absolute_row = row_index + row_delta
                    if absolute_row < n_rows:
                        ensure_cols(absolute_column + 1)
                        occupied[absolute_row][absolute_column] = True
            column_index += colspan
    headers_text: list[str] = []
    for column_index in range(max_cols):
        covering = [
            cell
            for cell in header_cells
            if cell.col_index <= column_index < cell.col_index + cell.col_span
            and cell.text.strip()
        ]
        if not covering:
            headers_text.append("")
            continue
        covering.sort(key=lambda cell: (cell.row_index, cell.col_index))
        # Use one raw leaf label per column (no concatenation across rows).
        leaf_cell = covering[-1]
        headers_text.append(leaf_cell.text.strip())
    return header_cells, headers_text, max_cols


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


_PLAIN_NUMBER = re.compile(r"^[-+]?\d+(\.\d+)?$")  # -41, 8.2


def _looks_numeric(text: str) -> bool:
    compact = text.replace(" ", "").replace(",", ".")
    return bool(_PLAIN_NUMBER.match(compact))


_PVALUE_CELL = re.compile(
    r"(?i)^(?:p\s*)?[<>≤≥]=?\s*\d*\.?\d+\**(?:\s*\([^)]*\))?$"
)  # p < 0.001, p<=2.34, <0.001
_TRAILING_STARS = re.compile(r"\*+$")  # 4.70***


_NUMBER_WITH_PARENS = re.compile(
    r"^[-+]?\d+(\.\d+)?\**\s*\([^)]*\)$"
)  # -41 (4), 8.2 (1.3), 13.9* (R>L)


_CLUSTER_SIZE_COMPARE = re.compile(r"(?i)cluster\s*sizes?\s*[<>≤≥]")

_AAL_REGION = re.compile(
    r"(?i)^[a-z]+(?:_[a-z0-9]+){1,}_[lr]$"
)  # Frontal_Inf_Tri_L (Automated Anatomical Labeling)

_NAMED_TOKEN = re.compile(r"[A-Za-z]")


def _looks_numeric_or_ns(text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return True
    if _STATISTIC_CELL.match(normalized):
        return True
    if normalized.lower() in {"n.s.", "ns", "n/a", "na", "-", "—"}:
        return True
    compact = _TRAILING_STARS.sub("", normalized.replace(" ", "").replace(",", "."))
    if _looks_numeric(compact) or bool(
        _NUMBER_WITH_PARENS.match(normalized.replace(",", "."))
    ):
        return True
    return bool(_PVALUE_CELL.match(compact))


def _side_is_named_condition(side: str) -> bool:
    """True when a contrast side names a condition (letters required, not a number)."""
    side = normalize_text(side)
    if not side or _looks_numeric_or_ns(side):
        return False
    return bool(_NAMED_TOKEN.search(side))


def looks_like_map_label(text: str) -> bool:
    """True for a named contrast or main-effect map label.

    Matches comparisons of two named conditions (AD vs CN, SR > HC,
    PD compared to controls), condition-vs-rest (All-Rest), and
    main-effect banners (Main effect of ownership).
    """
    normalized = normalize_text(text)
    if not normalized or _looks_numeric_or_ns(normalized):
        return False
    if _CLUSTER_SIZE_COMPARE.search(normalized):
        return False
    stripped = _STATS_CLAUSE.sub("", normalized)
    stripped = re.sub(r"\s+,", ",", stripped).strip(" ,")
    if not stripped:
        return False
    if _MAIN_EFFECT.search(stripped):
        return True
    matched = _CONTRAST_SIDES.match(stripped)
    if matched is not None:
        left, right = matched.group(1), matched.group(2)
        return _side_is_named_condition(left) and _side_is_named_condition(right)
    if spaced_condition_contrast(stripped) is not None:
        return True
    rest_match = _CONDITION_VS_REST.match(stripped) or _REST_VS_CONDITION.match(stripped)
    if rest_match is None:
        return False
    return _side_is_named_condition(rest_match.group(1))


def banner_text_role(text: str) -> str:
    """Classify banner text into one role category.
    
    Returns:
        str: One of: alias | subsection | lettered | map | note | chrome | other
        
    Order:
        - alias before map (since (SF-W>AF-W) matches both)
        - subsection (i), (ii)
        - lettered a., b.
        - map (AD vs CN)
        - note (No activations found)
        - chrome (network / AAL / MIDLINE / anatomy / participant)
        - other
    """
    normalized = normalize_text(text)
    if not normalized:
        return "other"
    
    # alias: short parenthetical like (SF-W>AF-W)
    if _ABBREV_SECTION.match(normalized):
        # But not roman/numeric subsections
        if not _SUBSECTION_LIKE.match(normalized):
            return "alias"
    
    # subsection: (i), (ii), (1)
    if _SUBSECTION_LIKE.match(normalized):
        return "subsection"
    
    # lettered: a., b., (a)
    if _LETTERED.match(normalized):
        return "lettered"
    
    # map label
    if looks_like_map_label(normalized):
        return "map"
    
    # note
    if looks_like_note_section(normalized):
        return "note"
    
    # chrome: network / AAL / MIDLINE / anatomy / participant
    if _PARTICIPANT_BANNER.search(normalized):
        return "chrome"
    if _ANATOMY_IN_CELL.match(normalized):
        return "chrome"
    if _MIDLINE.search(normalized) or _AAL_REGION.match(normalized):
        return "chrome"
    if _NETWORK_BANNER.search(normalized):
        return "chrome"
    
    return "other"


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


_DEGREES_OF_FREEDOM = re.compile(r"(?i)^[tfz]\s*\(\s*\d+(\s*,\s*\d+)?\s*\)$")  # t(21), F(1, 20)


def _banner_filled_cells(tds: list[etree._Element]) -> list[etree._Element]:
    """Non-empty cells, ignoring a degrees-of-freedom note like "t(21)"."""
    filled = [td for td in tds if cell_text(td)]
    if len(filled) <= 1:
        return filled
    return [td for td in filled if not _DEGREES_OF_FREEDOM.match(cell_text(td))]


def is_section_row(table_row: etree._Element, n_cols: int) -> bool:
    """True for a full-width banner row (label_spans_col signal).

    A banner is either one cell whose colspan covers the row, or one
    non-empty map-like cell whose empty siblings fill the rest of the row.
    """
    tds = table_row.findall("./td")
    if not tds:
        return False
    filled = _banner_filled_cells(tds)
    if len(filled) != 1:
        return False
    text = cell_text(filled[0])
    # A parenthetical coordinate, "(30, -74, 28)", matches the alias
    # pattern. It is a peak that did not fit the other columns.
    if split_xyz_triplet(text) is not None:
        return False
    role = banner_text_role(text)
    if role not in {"map", "alias", "subsection", "lettered"}:
        return False
    if len(tds) == 1:
        colspan = int(filled[0].get("colspan") or 1)
        return colspan >= max(n_cols - 1, 1) or colspan >= 6
    width = sum(int(td.get("colspan") or 1) for td in tds)
    return width >= max(n_cols - 1, 1)


def is_note_banner_row(table_row: etree._Element, n_cols: int) -> bool:
    """Full-width row that only states absence of results (not a map label)."""
    tds = table_row.findall("./td")
    if not tds:
        return False
    filled = [td for td in tds if cell_text(td)]
    if len(filled) != 1:
        return False
    text = cell_text(filled[0])
    if not text or not looks_like_note_section(text):
        return False
    if len(tds) == 1:
        colspan = int(filled[0].get("colspan") or 1)
        return colspan >= max(n_cols - 1, 1) or colspan >= 6
    width = sum(int(td.get("colspan") or 1) for td in tds)
    return width >= max(n_cols - 1, 1)


_NOTE_SECTION = re.compile(
    r"(?i)\b("
    r"no\s+deactivations?\s+found"
    r"|no\s+activations?\s+found"
    r"|no\s+significant"
    r"|none\s+found"
    r"|none\s+significant"
    r"|no\s+activated\s+clusters?"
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

    Abbreviation banners like '(SF-W>AF-W)' do not count as nesting triggers as they are abbreviations of the map labels.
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
            # Only nest when the second consecutive banner is an inner map label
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


def strip_lettered_peer_prefix(text: str) -> str:
    """Drop '(a)' / '(b)' peer markers; keep roman '(i)' subsection labels."""
    return _LETTERED_PEER_PREFIX.sub("", normalize_text(text)).strip()


def looks_like_non_map_banner(text: str) -> bool:
    """True for network / participant / lobe banners that are not map labels."""
    return banner_text_role(text) == "chrome"


def looks_like_abbreviation_section(text: str) -> bool:
    """True for alias banners like '(SF-W>AF-W)' after a long map-label title."""
    return banner_text_role(text) == "alias"


def looks_like_inner_section(text: str) -> bool:
    """Inner banner under a group: map-label operators or (i)/(ii) subsections."""
    role = banner_text_role(text)
    return role in {"map", "subsection"}


def tbody_data_width(rows: list[etree._Element]) -> int:
    """Widest multi-cell body row (colspans included). Banner rows are ignored."""
    widths: list[int] = []
    for table_row in rows:
        cells = table_row.xpath("./td|./th")
        if len(cells) <= 1:
            continue
        span_sum = sum(int(cell.get("colspan") or 1) for cell in cells)
        widths.append(span_sum)
    return max(widths) if widths else 0


def expand_tbody_grid(
    table_element: etree._Element, n_cols: int
) -> list[list[str]]:
    """Expand tbody rowspan/colspan into a dense text grid (one list per row).

    Short rows are left-padded to the widest *body* row, not the header width.
    A leftover header cell (Size / (voxels)) must not invent an empty column.
    Padding is reduced by cells already filled from a previous rowspan.
    """
    tbody = table_element.find(".//tbody")
    if tbody is None:
        return []

    rows = tbody.findall("./tr")
    if not rows:
        return []
    body_width = min(tbody_data_width(rows), max(n_cols, 1)) # Prevent excessive empty columns
    width = max(body_width, 1)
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

        # Left-pad when this row is shorter than other body rows.
        # Counting occupied cells stops a hemisphere rowspan from stacking
        # with another leading empty pad.
        span_sum = sum(colspan for _, colspan, _ in raw_cells)
        occupied_count = sum(1 for flag in occupied[row_index] if flag)
        if (
            column_index == 0
            and raw_cells
            and span_sum + occupied_count < body_width
            and not occupied[row_index][0]
        ):
            pad = body_width - span_sum - occupied_count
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


_STATISTIC_HEADER = re.compile(
    r"(?i)^\s*(?:"
    r"(?:[ftzpr]|beta|vol(?:ume)?|cluster\s+size|voxels?)(?=\s*(?:\(|mm|$))|"
    r"[ftzp][\s-]?(?:values?|scores?|stat(?:istics?)?|max)\b|"
    r"(?:peak|max(?:imum)?)\s+[tz]\b|"
    r"side\s+effect|state\s+by\s+side"
    r")"
)


def _header_blocks_label_column(header: str) -> bool:
    """True when a header names a statistic or a coordinate column.

    A comparison sign inside such a header ("F value (best>worst)") is the
    test direction, not a contrast label for the rows.
    """
    normalized = normalize_text(header)
    if not normalized:
        return False
    if is_coord_header(normalized):
        return True
    return _STATISTIC_HEADER.search(normalized) is not None


def find_rowspan_label_column(
    table_element: etree._Element,
    n_cols: int,
    headers: list[str] | None = None,
) -> int | None:
    """Column whose cells label multiple data rows as one map.

    Prefers non-numeric, map-like labels, including empty-cell carry-forward
    when HTML rowspan is 1. Ignores cluster-size style numeric cells.
    Header keywords (Contrast/Protocols/…) are a boost only.
    
    Returns the column if it has rowspan >= 2 map labels OR at least two 
    allowlisted contrasts (even with anatomy in the same column).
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
    last_map_like: list[bool] = [False] * width
    map_like_count = [0] * width
    has_rowspan_map = [False] * width
    blocked_columns: set[int] = set()
    # Count map labels in headers first
    if headers:
        for column_index, header in enumerate(headers):
            if column_index >= width:
                continue
            if _header_blocks_label_column(header):
                blocked_columns.add(column_index)
                continue
            if looks_like_map_label(header):
                map_like_count[column_index] += 1
                scores[column_index] += 2.0
            if header_looks_like_comparison(header):
                scores[column_index] += 3.0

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
                last_map_like.extend([False] * extra)
                map_like_count.extend([0] * extra)
                has_rowspan_map.extend([False] * extra)
            if colspan == 1 and text and looks_like_map_label(text):
                if is_section_row(table_row, width):
                    column_index += colspan
                    continue
                map_like_count[column_index] += 1
                if rowspan >= 2:
                    scores[column_index] += 2.0 * rowspan
                    has_rowspan_map[column_index] = True
                else:
                    scores[column_index] += 1.0
                last_map_like[column_index] = True
            elif colspan == 1 and not text and last_map_like[column_index]:
                scores[column_index] += 1.0
            else:
                if colspan == 1 and text:
                    last_map_like[column_index] = False
            for column_delta in range(colspan):
                for row_delta in range(rowspan):
                    absolute_row = row_index + row_delta
                    if absolute_row < n_rows and column_index + column_delta < width:
                        occupied[absolute_row][column_index + column_delta] = True
            column_index += colspan

                
    best_column: int | None = None
    best_score = 0.0
    for column_index, score in enumerate(scores):
        if column_index in blocked_columns:
            continue
        if score > best_score:
            best_score = score
            best_column = column_index

    # Gate: score >= 2 AND (has rowspan map OR at least 2 allowlisted contrasts)
    if best_column is not None and best_score >= 2.0:
        if has_rowspan_map[best_column] or map_like_count[best_column] >= 2:
            return best_column
    return None



def is_headers_label_layout(
    headers: list[str],
    xyz_groups: list[tuple[int, int, int]],
    *,
    xyz_group_labels: list[str] | None = None,
) -> bool:
    """True when multiple xyz groups carry distinct map-identity headers."""
    if len(xyz_groups) < 2 or not headers:
        return False
    stems = (
        list(xyz_group_labels)
        if xyz_group_labels is not None and len(xyz_group_labels) == len(xyz_groups)
        else [xyz_group_stem(headers, group) for group in xyz_groups]
    )
    stems = [stem for stem in stems if stem]
    if len(set(stems)) < 2:
        return False
    labelish = sum(1 for stem in stems if header_group_looks_like_label(stem))
    return labelish >= 2


def analyze_table_layout(
    table_element: etree._Element,
    *,
    headers: list[str] | None = None,
) -> TableLayoutAnalysis:
    """Compute headers + xyz groups + mode in one pass.

    This is the canonical entrypoint for consumers that need multiple
    layout artifacts, so we avoid repeating header/thead work.

    XYZ selection pipeline:
    1) Extract canonical ``header_cells`` with visual geometry.
    2) Derive xyz candidates from header-cell rules.
    3) Validate candidates with tbody evidence, preferring coordinate-name
       spans over misaligned axis leaves.
    """
    thead_metadata = extract_thead_metadata(table_element)
    headers = headers if headers is not None else thead_metadata.headers_text
    n_cols = infer_n_cols(table_element, headers)
    header_cells_payload: list[HeaderCellDict] = [
        {
            "text": cell.text,
            "col_index": cell.col_index,
            "col_span": cell.col_span,
            "row_span": cell.row_span,
            "row_index": cell.row_index,
        }
        for cell in thead_metadata.header_cells
    ]
    header_xyz_candidates = extract_xyz_candidates_from_header_cells(
        header_cells_payload, max_cols=max(thead_metadata.max_cols, n_cols)
    )
    tbody_grid = expand_tbody_grid(table_element, n_cols)
    xyz_groups = select_xyz_groups_from_candidates(
        tbody_grid=tbody_grid,
        candidates=header_xyz_candidates,
        header_cells=header_cells_payload,
    )
    xyz_group_labels = [
        xyz_group_label_from_header_cells(header_cells_payload, group)
        for group in xyz_groups
    ]

    sections = has_section_rows(table_element, n_cols)
    nested_sections = has_nested_section_rows(table_element, n_cols) if sections else False
    label_col = find_rowspan_label_column(table_element, n_cols, headers=headers)
    
    # Priority (agreed taxonomy):
    # 1. headers_label — only when body does not already define leaves
    # 2. two_level — nested banners, or banner + span column
    # 3. label_spans_row — rowspan / carry-forward column
    # 4. label_spans_col — flat banner rows
    # 5. single_map
    headers_label = is_headers_label_layout(
        headers,
        xyz_groups,
        xyz_group_labels=xyz_group_labels,
    )

    if headers_label and not sections and label_col is None:
        mode = TableMode.HEADERS_LABEL
    elif nested_sections or (sections and label_col is not None):
        mode = TableMode.TWO_LEVEL
    elif label_col is not None:
        mode = TableMode.LABEL_SPANS_ROW
    elif sections:
        mode = TableMode.LABEL_SPANS_COL
    else:
        mode = TableMode.SINGLE_MAP

    return TableLayoutAnalysis(
        headers=headers,
        n_cols=n_cols,
        mode=mode,
        label_col=label_col,
        xyz_groups=xyz_groups,
        xyz_group_labels=xyz_group_labels,
    )


def classify_table(
    table_element: etree._Element,
    *,
    headers: list[str] | None = None,
) -> tuple[TableMode, int | None, list[tuple[int, int, int]]]:
    """Compatibility wrapper returning (mode, label_col, xyz_groups)."""
    layout = analyze_table_layout(table_element, headers=headers)
    return layout.mode, layout.label_col, layout.xyz_groups
