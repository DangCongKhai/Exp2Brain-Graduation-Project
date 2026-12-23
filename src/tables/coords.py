"""Coordinate cell normalization and column detection (pubget-inspired)."""

from __future__ import annotations

import re
from typing import Any, Sequence, TypedDict

_CHAR_MAP = {
    0x2212: "-",
    0x2796: "-",
    0x2013: "-",
    0xFE63: "-",
    0xFF0D: "-",
    0xFF0B: "+",
}

_TRIPLET = r"""(?ix)
    ^{prefix}
    [\[({{]?
    \s*(?P<x>{x_pat})\s*(?:,|;|\s)\s*
    (?P<y>{y_pat})\s*(?:,|;|\s)\s*
    (?P<z>{z_pat})\s*
    [])}}]?
    {postfix}$"""

_COORD_HEAD_XYZ = re.compile(
    r"(?ix)"
    r"\bxyz\b"
    r"|"
    # "MNI coordinatesX Y Z" / "coordinatesXYZ" / "Coordinates x/y/z"
    r"coordinates?\s*x[\s,;/]*y[\s,;/]*z"
    r"|"
    r"coords?\s*x[\s,;/]*y[\s,;/]*z"
    r"|"
    r"\bx[\s,;/]*y[\s,;/]*z\b"
)

_COORD_HEAD_NAME = r"""(?ix)
    .*
    (?:
    coordinate
    |
    \bcoords?\b
    |
    talairach
    |
    \btal\b
    |
    \bmni\b
    |
    peaks?\s*[\(\[]?\s*(?:mm|mni|tal(?:airach)?)
    |
    \bmaxima\b
    )
    .*
    """

_NB_PATTERN = r"[-+]?\s*(\d+(\.\d*)?|\.\d+)(\s*[eE][-+]?\d+)?"

_COORD_DATA_TRIPLET = _TRIPLET.format(
    x_pat=_NB_PATTERN,
    y_pat=_NB_PATTERN,
    z_pat=_NB_PATTERN,
    prefix=r"\s*",
    postfix=r"\s*",
)
# Same triple, without ^ and $, so one cell can hold several peaks.
# A following peak may be glued on by a minus sign ("−8−42").
_COORD_DATA_TRIPLET_REPEAT = re.compile(
    r"""(?ix)
    [\[({{]?
    \s*(?P<x>"""
    + _NB_PATTERN
    + r""")\s*(?:,|;|\s)\s*
    (?P<y>"""
    + _NB_PATTERN
    + r""")\s*(?:,|;|\s)\s*
    (?P<z>"""
    + _NB_PATTERN
    + r""")\s*
    [])}}]?
    """
)

_COMPARISON_KEYWORD = re.compile(
    r"(?i)\b(comparisons?|contrasts?|conditions?|protocols?)\b"
)
_COMPARISON_NOISE = re.compile(
    r"(?i)\b(ba|brodmann|voxel|voxels|coordinate|[xyz]|p-?value|t-?value|"
    r"z-?value|cluster|size|region|area)\b"
)

_FIELD_STRENGTH = re.compile(r"(?i)\b(\d+(?:\.\d+)?\s*T)\b")
_AXIS_SUFFIX = re.compile(r"(?i)\s*[xyz]\s*$")
# Axis letter as its own token (not the "x" inside "maxima" etc.)
_AXIS_LETTER = re.compile(r"(?i)(?:^|[^a-z])[xyz](?:[^a-z]|$)")
_CONTRAST_IN_LABEL = re.compile(
    r"(?:>|≥|<=|vs\.?|versus|\bminus\b|–|-)", re.I
)

_COORD_SPACE_MNI = re.compile(
    r"(?i)\bmni(?:[-\s]?152)?\b|montreal\s+neurological\s+institute"
)
_COORD_SPACE_TAL = re.compile(r"(?i)talairach(?:[-\s]tournoux)?|\btal\b")
_HEADER_SIDE_LEFT = re.compile(r"(?i)\bleft\b")
_HEADER_SIDE_RIGHT = re.compile(r"(?i)\bright\b")
_HEADER_SIDE_PATIENTS = re.compile(r"(?i)\bpatients?\b")
_HEADER_SIDE_CONTROLS = re.compile(r"(?i)\bcontrols?\b")
_STAT_AXIS_NOISE = re.compile(
    r"(?i)("
    r"z\s*-?\s*score|"
    r"z\s*max|zmax|"
    r"z\s*mean|zmean|"
    r"t-?value|"
    r"p-?value|"
    r"\bmax(?:imum)?\s*z\b|"
    r"\bpeak\s*z\b"
    r")"
)
# Axis letter as its own token, including "x (mm)" / "T-x".
_AXIS_TOKEN = re.compile(r"(?i)(?:^|[^a-z])([xyz])(?=[^a-z]|$)")


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    text = str(value).translate(_CHAR_MAP)
    text = text.replace("\xa0", " ").replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_number_token(value: str) -> str:
    text = normalize_text(value)
    text = re.sub(r"([+\-])\s+", r"\1", text)
    return text


def to_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = normalize_number_token(value)
    if not text:
        return None
    # Strip trailing parenthetical SD / notes: "-41 (4)", "-41(4)"
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    if not text:
        return None
    try:
        return float(text) # No rounding
    except ValueError:
        return None


def _triplet_from_match(found: re.Match[str]) -> tuple[float, float, float] | None:
    x = to_float(found.group("x"))
    y = to_float(found.group("y"))
    z = to_float(found.group("z"))
    if x is None or y is None or z is None:
        return None
    return (x, y, z)


def split_all_xyz_triplets(cell: str) -> list[tuple[float, float, float]]:
    """Return every x, y, z triple written in one cell.

    Args:
        cell (str): A coordinate cell. Several peaks may be separated by
            spaces, or glued where one z meets the next minus sign.

    Returns:
        list[tuple[float, float, float]]: Peaks in left-to-right order.
    """
    peaks: list[tuple[float, float, float]] = []
    for found in _COORD_DATA_TRIPLET_REPEAT.finditer(normalize_text(cell)):
        coord = _triplet_from_match(found)
        if coord is not None:
            peaks.append(coord)
    return peaks


def peaks_in_packed_cell(cell: str) -> list[tuple[float, float, float]]:
    """Return the peaks written in one coordinate cell.

    Several peaks are kept only when the cell contains more than one distinct
    triple, including a later triple glued on by a minus sign. A single triple
    is kept only when it is the whole cell. A trailing comma, a repeated
    parenthetical, or a trailing letter does not become an extra peak.

    Args:
        cell (str): Text of one packed x, y, z cell.

    Returns:
        list[tuple[float, float, float]]: Peaks in left-to-right order.
    """
    distinct: list[tuple[float, float, float]] = []
    for coord in split_all_xyz_triplets(cell):
        if coord not in distinct:
            distinct.append(coord)
    if len(distinct) >= 2:
        return distinct
    single = split_xyz_triplet(cell)
    if single is None:
        return []
    return [single]


def split_xyz_triplet(cell: str) -> tuple[float, float, float] | None:
    found = re.match(_COORD_DATA_TRIPLET, normalize_text(cell))
    if found is None:
        return None
    return _triplet_from_match(found)


def is_coord_header(text: str) -> bool:
    """True when a header is a single combined xyz column (not split leaf)."""
    t = normalize_text(text)
    if not t:
        return False
    if _COORD_HEAD_XYZ.search(t):
        return True
    if re.match(_COORD_HEAD_NAME, t) and not _AXIS_LETTER.search(t):
        return True
    return False


class HeaderCellDict(TypedDict):
    text: str
    col_index: int
    col_span: int
    row_span: int
    row_index: int


def _cell_value(cell: HeaderCellDict | Any, key: str) -> Any:
    if isinstance(cell, dict):
        return cell.get(key)
    return getattr(cell, key)


def _cell_range(cell: HeaderCellDict | Any) -> tuple[int, int]:
    start = int(_cell_value(cell, "col_index") or 0)
    span = int(_cell_value(cell, "col_span") or 1)
    return start, start + max(span - 1, 0)


def _cell_text(cell: HeaderCellDict | Any) -> str:
    return normalize_text(_cell_value(cell, "text") or "")


def _axis_letter_from_header(text: str) -> str | None:
    """Return x/y/z when a header names one axis leaf, else None.

    Accepts ``x``, ``x (mm)``, ``T-x (mm)``, ``coord x``. Rejects stat
    headers (z-score / max z / t-value / p-value) and combined xyz phrases.
    """
    normalized = normalize_text(text)
    if not normalized:
        return None
    # "Z-MAX X (mm)" names the x column. A bare "Z-MAX" stays a statistic.
    # "Peak Z" is handled with its Peak X / Peak Y neighbors, because a
    # lone "Peak z" header is a statistic.
    axis_leaf = re.match(
        r"(?i)^(?:z-?max|zmax)\s+([xyz])(?:\s*\([^)]*\))?$",
        normalized,
    )
    if axis_leaf is not None:
        return axis_leaf.group(1).lower()
    if re.match(r"(?i)^(?:z-?max|zmax)$", normalized):
        return None
    # "Max Z (mm)" names the z coordinate. "Max z-score" and a bare "Max Z"
    # have no unit, so they stay statistics.
    if re.match(r"(?i)^max(?:imum)?\s+z\s*\([^)]+\)$", normalized):
        return "z"
    if _STAT_AXIS_NOISE.search(normalized):
        return None
    if _COORD_HEAD_XYZ.search(normalized):
        return None
    letters = [match.group(1).lower() for match in _AXIS_TOKEN.finditer(normalized)]
    unique = {letter for letter in letters}
    if len(unique) != 1:
        return None
    return letters[0]


def _axis_triplets_from_cells(
    cells: Sequence[HeaderCellDict | Any],
) -> list[tuple[int, int, int]]:
    """Build x/y/z triplets from axis-labelled cells in one row or span."""
    axis_cells: list[tuple[int, str]] = []
    peak_groups: list[tuple[int, int, int]] = []
    current_peak: dict[str, int] = {}

    def flush_peak_group() -> None:
        if (
            {"x", "y", "z"} <= set(current_peak)
            and current_peak["x"] < current_peak["y"] < current_peak["z"]
        ):
            peak_groups.append(
                (current_peak["x"], current_peak["y"], current_peak["z"])
            )

    ordered_cells = sorted(
        cells,
        key=lambda cell: int(_cell_value(cell, "col_index") or 0),
    )
    for cell in ordered_cells:
        text = _cell_text(cell)
        peak_axis = re.match(
            r"(?i)^peak\s+([xyz])(?:\s*\([^)]*\))?$",
            text,
        )
        if peak_axis is not None:
            letter = peak_axis.group(1).lower()
            column = int(_cell_value(cell, "col_index") or 0)
            if letter == "x" and "x" in current_peak:
                flush_peak_group()
                current_peak = {}
            current_peak[letter] = column
        axis = _axis_letter_from_header(text)
        if axis is None:
            continue
        axis_cells.append((int(_cell_value(cell, "col_index") or 0), axis))
    flush_peak_group()
    axis_cells.sort(key=lambda item: item[0])
    triplets: list[tuple[int, int, int]] = []
    index = 0
    while index < len(axis_cells):
        col_index, axis = axis_cells[index]
        if axis != "x":
            index += 1
            continue
        y_col: int | None = None
        z_col: int | None = None
        for cursor in range(index + 1, len(axis_cells)):
            next_col, next_axis = axis_cells[cursor]
            if y_col is None and next_axis == "y" and next_col > col_index:
                y_col = next_col
            elif y_col is not None and next_axis == "z" and next_col > y_col:
                z_col = next_col
                break
        if y_col is not None and z_col is not None:
            triplets.append((col_index, y_col, z_col))
        index += 1
    for peak_group in peak_groups:
        if peak_group not in triplets:
            triplets.append(peak_group)
    return triplets


_STAT_PACKED_COLUMN = re.compile(
    r"(?i)\b("
    r"sd|s\.d\.|std\.?|standard\s+deviation|"
    r"voxel|voxels|volume|cluster|size|"
    r"t-?value|t-?score|z-?score|p-?value|peak\s*z"
    r")\b"
)


def _packed_column_is_statistic(
    cells_by_row: dict[int, list[HeaderCellDict | Any]],
    row_indices: Sequence[int],
    parent_row: int,
    column: int,
) -> bool:
    """True when the leaf under ``column`` is a statistic, not a coordinate.

    A header such as "Coordinates (x, y, z)" can span both the mean and the
    standard deviation. The mean column is a peak. The SD column is not.

    Args:
        cells_by_row: Header cells grouped by row index.
        row_indices: Row indexes in the header.
        parent_row: Row of the spanning coordinate header.
        column: Column to test.

    Returns:
        bool: Whether a single-column leaf names a statistic.
    """
    for row_index in row_indices:
        if row_index <= parent_row:
            continue
        for cell in cells_by_row.get(row_index, []):
            start, end = _cell_range(cell)
            if start != column or end != column:
                continue
            if _STAT_PACKED_COLUMN.search(_cell_text(cell)):
                return True
    return False


def _packed_and_split_candidates(
    start: int, end: int
) -> list[tuple[int, int, int]]:
    """Packed (col,col,col) plus the left-aligned split triplet when width >= 3."""
    candidates = [(start, start, start)]
    if end >= start + 2:
        candidates.append((start, start + 1, start + 2))
    return candidates


def _span_window_candidates(
    start: int, end: int
) -> list[tuple[int, int, int]]:
    """Packed triplet plus every adjacent (i,i+1,i+2) window in the span."""
    candidates = [(start, start, start)]
    if end < start + 2:
        return candidates
    for column_index in range(start, end - 1):
        candidates.append((column_index, column_index + 1, column_index + 2))
    return candidates


def _descendant_cells_in_span(
    cells_by_row: dict[int, list[HeaderCellDict | Any]],
    row_indices: Sequence[int],
    parent_row: int,
    start: int,
    end: int,
) -> list[HeaderCellDict | Any]:
    """Cells in rows below ``parent_row`` whose columns overlap [start, end]."""
    found: list[HeaderCellDict | Any] = []
    for row_index in row_indices:
        if row_index <= parent_row:
            continue
        for cell in cells_by_row[row_index]:
            column_start, column_end = _cell_range(cell)
            if column_end < start or column_start > end:
                continue
            found.append(cell)
    return found


def _side_anchor(text: str) -> str | None:
    """Return a side/group anchor key, or None when the cell is not one."""
    normalized = normalize_text(text)
    if not normalized:
        return None
    has_left = bool(_HEADER_SIDE_LEFT.search(normalized))
    has_right = bool(_HEADER_SIDE_RIGHT.search(normalized))
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    if _HEADER_SIDE_PATIENTS.search(normalized):
        return "patients"
    if _HEADER_SIDE_CONTROLS.search(normalized):
        return "controls"
    return None


def _side_subspans(
    descendant_cells: Sequence[HeaderCellDict | Any],
    start: int,
    end: int,
) -> list[tuple[int, int]]:
    """Column ranges for left/right or patients/controls anchors under a span.

    A side banner with colspan >= 3 already names its xyz block; do not extend
    the last side through trailing stat columns (zmax / zmean / mm3).
    """
    anchors: list[tuple[int, int, str]] = []
    seen_sides: set[str] = set()
    ordered = sorted(descendant_cells, key=lambda cell: _cell_range(cell)[0])
    for cell in ordered:
        side = _side_anchor(_cell_text(cell))
        if side is None or side in seen_sides:
            continue
        column_start, column_end = _cell_range(cell)
        if column_start < start or column_start > end:
            continue
        seen_sides.add(side)
        anchors.append((column_start, column_end, side))
    if not anchors:
        return []
    anchors.sort(key=lambda item: item[0])
    spans: list[tuple[int, int]] = []
    for index, (side_start, own_end, _side) in enumerate(anchors):
        if index + 1 < len(anchors):
            side_end = anchors[index + 1][0] - 1
        elif own_end >= side_start + 2:
            side_end = own_end
        else:
            side_end = end
        side_end = max(side_end, own_end)
        if side_end >= side_start:
            spans.append((side_start, min(side_end, end)))
    return spans


def _dedupe_candidates(
    candidates: Sequence[tuple[int, int, int]],
    max_cols: int,
) -> list[tuple[int, int, int]]:
    deduped: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        if min(candidate) < 0 or max(candidate) >= max_cols:
            continue
        seen.add(candidate)
        deduped.append(candidate)
    return deduped


def xyz_group_label_from_header_cells(
    header_cells: Sequence[HeaderCellDict | Any],
    group: tuple[int, int, int],
) -> str:
    """Build a readable label for one xyz group from structured header cells.

    Uses cells covering the group's first column and concatenates unique
    row-ordered raw cell texts, while skipping axis leaves (x/y/z) and
    coordinate-name banners (MNI / Talairach).
    """
    first_column = group[0]
    covering_cells = []
    for cell in header_cells:
        start, end = _cell_range(cell)
        if start <= first_column <= end:
            covering_cells.append(cell)
    covering_cells.sort(key=lambda cell: int(_cell_value(cell, "row_index") or 0))
    parts: list[str] = []
    for cell in covering_cells:
        text = _cell_text(cell)
        if not text or _axis_letter_from_header(text) is not None:
            continue
        if is_coord_header(text):
            continue
        if not parts or parts[-1] != text:
            parts.append(text)
    return " ".join(parts).strip()


def extract_xyz_candidates_from_header_cells(
    header_cells: Sequence[HeaderCellDict | Any],
    *,
    max_cols: int,
) -> list[tuple[int, int, int]]:
    """Extract xyz candidates from structured header geometry and text.

    Walks ``cells_by_row`` in row order and handles three cases:
    - axis leaves on the current row (``x`` / ``x (mm)`` / ``T-x``)
    - coordinate headers that already name xyz
    - coordinate headers without xyz: inspect only descendant rows
      (``row_index + 1 ..``) inside the header span for side labels or
      axis leaves; otherwise seed packed + sliding triplets
    """
    cells_by_row: dict[int, list[HeaderCellDict | Any]] = {}
    for cell in header_cells:
        row_index = int(_cell_value(cell, "row_index") or 0)
        cells_by_row.setdefault(row_index, []).append(cell)
    row_indices = sorted(cells_by_row)
    for row_index in row_indices:
        cells_by_row[row_index].sort(
            key=lambda cell: int(_cell_value(cell, "col_index") or 0)
        )

    candidates: list[tuple[int, int, int]] = []
    for row_index in row_indices:
        row_cells = cells_by_row[row_index]
        # Case A: axis leaves on this row.
        candidates.extend(_axis_triplets_from_cells(row_cells))
        for cell in row_cells:
            text = _cell_text(cell)
            if not text or not is_coord_header(text):
                continue
            start, end = _cell_range(cell)
            # Case B: header already names xyz. Each column of the span can
            # be its own packed triple (left and right). A statistic leaf
            # under the span, such as SD, is not a coordinate column.
            if _COORD_HEAD_XYZ.search(text):
                for column in range(start, end + 1):
                    if _packed_column_is_statistic(
                        cells_by_row, row_indices, row_index, column
                    ):
                        continue
                    candidates.append((column, column, column))
                if end >= start + 2:
                    candidates.append((start, start + 1, start + 2))
                continue
            # Case C: coord span without xyz — look only at rows below.
            descendants = _descendant_cells_in_span(
                cells_by_row, row_indices, row_index, start, end
            )
            axis_triplets = _axis_triplets_from_cells(descendants)
            if axis_triplets:
                candidates.extend(axis_triplets)
            side_spans = _side_subspans(descendants, start, end)
            if side_spans:
                for side_start, side_end in side_spans:
                    candidates.extend(_span_window_candidates(side_start, side_end))
            elif axis_triplets:
                candidates.extend(_packed_and_split_candidates(start, end))
            else:
                candidates.extend(_span_window_candidates(start, end))
    return _dedupe_candidates(candidates, max_cols)



def is_xyz_triplet_headers(cols: Sequence[str]) -> bool:
    """True when three consecutive headers form an x/y/z column group.

    Accepts either explicit axis letters (``x``/``y``/``z``) or three
    consecutive coordinate-named headers (e.g. repeated
    ``Talairach coordinates``). Rejects headers that already encode a full
    xyz phrase in one cell (``MNI coordinatesX Y Z``).
    """
    if len(cols) < 3:
        return False
    a, b, c = (normalize_text(x) for x in cols[:3])
    # Split leaves must not be combined-in-one-header columns.
    if (
        _COORD_HEAD_XYZ.search(a)
        or _COORD_HEAD_XYZ.search(b)
        or _COORD_HEAD_XYZ.search(c)
    ):
        return False
    if (
        re.search(r"\bx\b", a, re.I)
        and re.search(r"\by\b", b, re.I)
        and re.search(r"\bz\b", c, re.I)
    ):
        return True
    if (
        re.match(_COORD_HEAD_NAME, a)
        and re.match(_COORD_HEAD_NAME, b)
        and re.match(_COORD_HEAD_NAME, c)
        and not _AXIS_LETTER.search(a)
        and not _AXIS_LETTER.search(b)
        and not _AXIS_LETTER.search(c)
    ):
        return True
    return False


def find_xyz_column_groups(
    headers: Sequence[str],
    *,
    colspan_xyz_groups: Sequence[tuple[int, int, int]] | None = None,
) -> list[tuple[int, int, int]]:
    """Find combined or split xyz groups from flattened header labels."""
    found: list[tuple[int, int, int]] = []
    covered: set[int] = set()
    for group in colspan_xyz_groups or ():
        xi, yi, zi = group
        if xi == yi == zi:
            continue
        found.append((xi, yi, zi))
        covered.update((xi, yi, zi))

    pos = 0
    n_headers = len(headers)
    while pos < n_headers:
        if pos in covered:
            pos += 1
            continue
        if (
            pos + 2 < n_headers
            and pos + 1 not in covered
            and pos + 2 not in covered
            and is_xyz_triplet_headers(
            headers[pos : pos + 3]
            )
        ):
            found.append((pos, pos + 1, pos + 2))
            covered.update((pos, pos + 1, pos + 2))
            pos += 3
        elif is_coord_header(headers[pos]):
            found.append((pos, pos, pos))
            pos += 1
        else:
            pos += 1
    # Prefer explicit x/y/z triplets over single combined columns
    explicit = [g for g in found if g[0] != g[2]]
    return explicit or found



def xyz_group_hit_count(
    tbody_grid: Sequence[Sequence[str]], group: tuple[int, int, int]
) -> int:
    """Return number of rows where ``group`` yields a plausible coordinate."""
    return sum(1 for row in tbody_grid if extract_xyz_from_cells(row, group) is not None)


def _x_spread(
    tbody_grid: Sequence[Sequence[str]], group: tuple[int, int, int]
) -> float:
    """Range of parsed x values; larger spread prefers real xyz over z-score windows."""
    xs = []
    for row in tbody_grid:
        coord = extract_xyz_from_cells(row, group)
        if coord is not None:
            xs.append(coord[0])
    if len(xs) < 2:
        return 0.0
    return max(xs) - min(xs)


def _overlaps(candidate: tuple[int, int, int], picked: tuple[int, int, int]) -> bool:
    return bool(set(candidate) & set(picked))


def xyz_group_covered_by_coord_header(
    header_cells: Sequence[HeaderCellDict | Any],
    group: tuple[int, int, int],
) -> bool:
    """True when a coordinate-name header covers every column in ``group``.

    Used to prefer an MNI/Talairach peak span over misaligned x/y/z leaves
    (for example displacement millimetres whose ``z`` leaf sits on voxel count).
    """
    group_columns = {group[0], group[1], group[2]}
    for cell in header_cells:
        if not is_coord_header(_cell_text(cell)):
            continue
        start, end = _cell_range(cell)
        if group_columns <= set(range(start, end + 1)):
            return True
    return False


def _repair_duplicated_axis_column(
    tbody_grid: Sequence[Sequence[str]],
    group: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Move y off a column that only repeats x.

    A body cell for x can span the column where the header says y starts.
    That repeated number is not the y coordinate.

    Args:
        tbody_grid (Sequence[Sequence[str]]): Expanded body rows.
        group (tuple[int, int, int]): Candidate x, y, z columns.

    Returns:
        tuple[int, int, int]: The same group, or y shifted one column right.
    """
    x_index, y_index, z_index = group
    if not (x_index < y_index < z_index) or y_index + 1 >= z_index:
        return group
    compared = 0
    same = 0
    for row in tbody_grid:
        if z_index >= len(row):
            continue
        x_value = to_float(row[x_index])
        y_value = to_float(row[y_index])
        if x_value is None or y_value is None:
            continue
        compared += 1
        if x_value == y_value:
            same += 1
    if compared < 2 or same / compared < 0.8:
        return group
    shifted = (x_index, y_index + 1, z_index)
    if xyz_group_hit_count(tbody_grid, shifted) < 1:
        return group
    return shifted


def _group_sits_on_stat_column(
    header_cells: Sequence[HeaderCellDict | Any],
    group: tuple[int, int, int],
) -> bool:
    """True when an axis column is really a voxel or statistic cell.

    Args:
        header_cells (Sequence[HeaderCellDict | Any]): Structured thead cells.
        group (tuple[int, int, int]): Candidate x, y, z columns.

    Returns:
        bool: Whether one column of the group is a single stat header.
    """
    for column in {group[0], group[1], group[2]}:
        for cell in header_cells:
            start, end = _cell_range(cell)
            if start != column or end != column:
                continue
            text = _cell_text(cell)
            if _axis_letter_from_header(text):
                continue
            if _NON_COORD_LEAF.search(text):
                return True
    return False


def select_xyz_groups_from_candidates(
    tbody_grid: Sequence[Sequence[str]],
    candidates: Sequence[tuple[int, int, int]],
    *,
    header_cells: Sequence[HeaderCellDict | Any] | None = None,
    min_hit_count: int = 1,
    min_hit_ratio: float = 0.05,
) -> list[tuple[int, int, int]]:
    """Validate candidates with tbody evidence, then prefer coord-named spans.

    Candidate generation already comes from structured header cells. This step
    asks which candidates parse plausible coordinates. When at least one
    eligible candidate is covered by a coordinate-name header (MNI / Talairach
    / "coordinate"), axis-only triplets are dropped so displacement x/y/z does
    not compete with a real peak span. Equal-hit overlapping windows prefer
    the one with a larger x-value spread so a leading z-score column does not
    beat a shifted xyz triplet.

    Args:
        tbody_grid (Sequence[Sequence[str]]): Expanded body rows.
        candidates (Sequence[tuple[int, int, int]]): Header-derived xyz groups.
        header_cells (Sequence[HeaderCellDict | Any] | None): Structured
            thead cells used to detect coordinate-name coverage.
        min_hit_count (int): Minimum rows that must parse as a coordinate.
        min_hit_ratio (float): Minimum fraction of non-empty rows.

    Returns:
        list[tuple[int, int, int]]: Selected xyz groups, left-to-right.
    """
    if not candidates:
        return []
    eligible_rows = sum(1 for row in tbody_grid if any(normalize_text(cell) for cell in row))
    if eligible_rows == 0:
        return []
    repaired: list[tuple[int, int, int]] = []
    seen_groups: set[tuple[int, int, int]] = set()
    for candidate in candidates:
        group = _repair_duplicated_axis_column(tbody_grid, candidate)
        if group in seen_groups:
            continue
        seen_groups.add(group)
        repaired.append(group)
    ranked: list[tuple[float, int, int, float, tuple[int, int, int]]] = []
    for candidate in repaired:
        hit_count = xyz_group_hit_count(tbody_grid, candidate)
        hit_ratio = hit_count / eligible_rows
        if hit_count < min_hit_count or hit_ratio < min_hit_ratio:
            continue
        # Prefer higher evidence, then split triplets over packed triplets.
        split_bonus = 1 if candidate[0] != candidate[2] else 0
        spread = _x_spread(tbody_grid, candidate)
        ranked.append((hit_ratio, hit_count, split_bonus, spread, candidate))
    if not ranked:
        return []
    if header_cells is not None:
        named_groups = [
            item[4]
            for item in ranked
            if xyz_group_covered_by_coord_header(header_cells, item[4])
        ]
        filtered = []
        for item in ranked:
            group = item[4]
            if _group_sits_on_stat_column(header_cells, group):
                continue
            covered = xyz_group_covered_by_coord_header(header_cells, group)
            overlaps_named = any(
                _overlaps(group, named) for named in named_groups
            )
            if named_groups and overlaps_named and not covered:
                continue
            filtered.append(item)
        ranked = filtered
    if not ranked:
        return []
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], -item[3], item[4][0]))

    selected: list[tuple[int, int, int]] = []
    for _ratio, _hits, _split, _spread, candidate in ranked:
        if candidate in selected:
            continue
        if any(_overlaps(candidate, picked) for picked in selected):
            continue
        selected.append(candidate)
    selected.sort(key=lambda group: group[0])
    return selected


_NON_COORD_LEAF = re.compile(
    r"(?i)\b(voxel|voxels|size|volume|cluster|t-?value|z-?value|p-?value|max\s*z)\b"
)


def _group_looks_like_non_coord(
    headers: Sequence[str], group: tuple[int, int, int]
) -> bool:
    """Reject triplets that clearly include voxel/stat columns as an axis."""
    for column_index, axis in zip(group, "xyz"):
        if column_index < 0 or column_index >= len(headers):
            return True
        header = headers[column_index]
        # e.g. "Size in voxels z" — has axis letter but is not a coordinate
        if _NON_COORD_LEAF.search(header) and not re.search(
            r"(?i)coord|mni|talairach|\btal\b", header
        ):
            return True
        # Bare "Max z" / "Peak z Value" as the z column of a fake triplet.
        # "Peak Z" beside Peak X and Peak Y is a coordinate axis.
        if axis == "z" and re.search(r"(?i)\b(max|peak)\s*z\b", header):
            if re.match(r"(?i)^peak\s+z(?:\s*\([^)]*\))?$", normalize_text(header)):
                continue
            if not re.search(r"(?i)coord|mni|talairach", header):
                return True
    return False


def is_plausible_brain_coord(coord: tuple[float, float, float]) -> bool:
    """Reject voxel counts / stats mistaken for stereotactic coords."""
    x, y, z = coord
    if any(abs(v) >= 150 for v in (x, y, z)):
        return False
    # All near-zero unit interval → not MNI/Talairach peaks
    if all(abs(v) <= 1 for v in (x, y, z)):
        return False
    return True


def extract_xyz_list_from_cells(
    cells: Sequence[str],
    xyz_group: tuple[int, int, int],
) -> list[tuple[float, float, float]]:
    """Extract every peak in one (x, y, z) column group.

    A packed group (the same column three times) can hold several triples
    in that one cell. Split columns still yield at most one peak.

    Args:
        cells (Sequence[str]): One body row.
        xyz_group (tuple[int, int, int]): Column indexes for x, y, and z.

    Returns:
        list[tuple[float, float, float]]: Plausible peaks, in cell order.
    """
    xi, yi, zi = xyz_group
    if min(xi, yi, zi) < 0:
        return []
    if xi == yi == zi:
        if xi >= len(cells):
            return []
        coords = peaks_in_packed_cell(cells[xi])
    else:
        if max(xi, yi, zi) >= len(cells):
            return []
        x = to_float(cells[xi])
        y = to_float(cells[yi])
        z = to_float(cells[zi])
        if x is None or y is None or z is None:
            return []
        coords = [(x, y, z)]
    return [coord for coord in coords if is_plausible_brain_coord(coord)]


def extract_xyz_from_cells(
    cells: Sequence[str],
    xyz_group: tuple[int, int, int],
) -> tuple[float, float, float] | None:
    """Extract the first x,y,z from a row given one column-index group.

    If all three indices are equal, treat that cell as an x,y,z triplet string.
    """
    peaks = extract_xyz_list_from_cells(cells, xyz_group)
    if not peaks:
        return None
    return peaks[0]


_SIDE_TOKEN = re.compile(r"(?i)^(l|r|lh|rh|left|right)$")


def looks_like_leading_omission(first_cell: str) -> bool:
    """True when the first cell of a short row is Side / numeric, not a region."""
    t = normalize_text(first_cell).rstrip(".")
    if not t:
        return True
    if _SIDE_TOKEN.match(t):
        return True
    if t.lower() in {"n.s.", "ns", "n/a", "na", "-", "—"}:
        return True
    if re.match(r"^[-+]?\d", t):
        return True
    return False


def left_pad_short_row(
    cells: Sequence[str], n_cols: int | None
) -> list[str]:
    """Left-pad omitted leading Region cells so xyz indices stay aligned."""
    cell_list = list(cells)
    if n_cols is None or not (0 < len(cell_list) < n_cols):
        return cell_list
    if not looks_like_leading_omission(cell_list[0]):
        return cell_list
    return [""] * (n_cols - len(cell_list)) + cell_list


def extract_all_xyz_from_cells(
    cells: Sequence[str],
    xyz_groups: Sequence[tuple[int, int, int]],
    *,
    n_cols: int | None = None,
) -> list[tuple[float, float, float]]:
    """Extract peaks from every xyz column group, with ragged-row padding."""
    cell_list = left_pad_short_row(cells, n_cols)
    found: list[tuple[float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()

    def _add(coord: tuple[float, float, float] | None) -> None:
        if coord is None or coord in seen:
            return
        seen.add(coord)
        found.append(coord)

    for group in xyz_groups:
        for coord in extract_xyz_list_from_cells(cell_list, group):
            _add(coord)
    return found


def find_comparison_column(headers: Sequence[str]) -> int | None:
    """Return a dedicated Contrast/Protocols column — not 'Main Contrasts BA'."""
    for i, h in enumerate(headers):
        t = normalize_text(h)
        if not t or not _COMPARISON_KEYWORD.search(t):
            continue
        # Reject span leftovers like "Main Contrasts BA" / "... X"
        if _COMPARISON_NOISE.search(t):
            continue
        return i
    return None


def header_looks_like_comparison(header: str) -> bool:
    """True when a single header contains Contrast/Protocols/Conditions keywords.
    
    Rejects span leftovers like 'Main Contrasts BA'.
    """
    t = normalize_text(header)
    if not t or not _COMPARISON_KEYWORD.search(t):
        return False
    # Reject span leftovers like "Main Contrasts BA" / "... X"
    if _COMPARISON_NOISE.search(t):
        return False
    return True


def xyz_group_stem(headers: Sequence[str], group: tuple[int, int, int]) -> str:
    """Header text for an xyz group with trailing axis letter removed."""
    xi = group[0]
    if xi < 0 or xi >= len(headers):
        return ""
    stem = normalize_text(headers[xi])
    stem = _AXIS_SUFFIX.sub("", stem).strip()
    # Drop redundant "coordinates" tails left after removing x
    stem = re.sub(r"(?i)\bcoordinates?\b\s*$", "", stem).strip()
    return stem


def split_header_leaf_label(stem: str) -> tuple[str | None, str | None]:
    """Split '1.5 T Words-pictures' into (field_strength, contrast)."""
    text = normalize_text(stem)
    if not text:
        return None, None
    m = _FIELD_STRENGTH.search(text)
    if m:
        field = normalize_text(m.group(1))
        rest = normalize_text(text[: m.start()] + text[m.end() :])
        rest = rest.strip(" -–—:")
        return field, rest or text
    return None, text


def header_group_looks_like_label(stem: str) -> bool:
    t = normalize_text(stem)
    if not t:
        return False
    if _FIELD_STRENGTH.search(t):
        return True
    if _CONTRAST_IN_LABEL.search(t) and len(t) >= 3:
        return True
    # Distinct condition names in headers (Right hand / Left hand) count
    # only when they are not pure axis/coord noise
    if re.search(r"(?i)\b(hand|words?|pictures?|objects?|faces?)\b", t):
        return True
    if re.search(r"(?i)\b(patients?|controls?)\b", t):
        return True
    return False


def reported_coordinate_space(*texts: str | None) -> str:
    """Return the space of the printed coordinates when the table states it.

    Args:
        *texts (str | None): Caption and table notes. Methods text is not included.

    Returns:
        str: ``MNI``, ``Talairach``, or ``""`` when the printed space is not stated.
        A conversion sentence names the destination. ``from MNI to Talairach``
        is Talairach. A methods sentence that only says images were normalized
        to MNI does not match.
    """
    blob = " ".join(normalize_text(text) for text in texts if text)
    if not blob:
        return ""
    to_talairach = re.search(
        r"(?i)from\s+mni(?:152)?\b.{0,80}?\b(?:to|into)\s+talairach",
        blob,
    )
    to_mni = re.search(
        r"(?i)from\s+talairach\b.{0,80}?\b(?:to|into)\s+mni(?:152)?\b",
        blob,
    )
    talairach_after_mni = re.search(
        r"(?i)talairach\b.{0,80}?\b(?:after|following)\b.{0,40}?\bmni(?:152)?\b",
        blob,
    )
    mni_after_talairach = re.search(
        r"(?i)\bmni(?:152)?\b.{0,80}?\b(?:after|following)\b.{0,40}?\btalairach\b",
        blob,
    )
    if to_talairach or talairach_after_mni:
        return "Talairach"
    if to_mni or mni_after_talairach:
        return "MNI"
    names_talairach = bool(_COORD_SPACE_TAL.search(blob))
    names_mni = bool(_COORD_SPACE_MNI.search(blob))
    printed = bool(re.search(r"(?i)\b(?:coordinates|peaks)\b", blob))
    if printed and names_talairach and not names_mni:
        return "Talairach"
    if printed and names_mni and not names_talairach:
        return "MNI"
    return ""


def detect_coordinate_space(*texts: str | None) -> str:
    """Return MNI or Talairach when exactly one space is named.

    If both MNI and Talairach appear (e.g. conversion wording), return
    ``unknown`` so a caller can escalate to an LLM rather than guessing.
    """
    blob = " ".join(normalize_text(t) for t in texts if t)
    found_mni = bool(_COORD_SPACE_MNI.search(blob))
    found_tal = bool(_COORD_SPACE_TAL.search(blob))
    if found_mni and found_tal:
        return "unknown"
    if found_mni:
        return "MNI"
    if found_tal:
        return "Talairach"
    return "unknown"


def slugify(label: str | None, *, fallback: str = "default") -> str:
    if not label:
        return fallback
    text = normalize_text(label).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text or fallback


