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
    # Glued leaves: "MNI coordinatesX Y Z" / "coordinatesXYZ"
    r"coordinates?\s*x\s*[, ]*\s*y\s*[, ]*\s*z"
    r"|"
    r"coords?\s*x\s*[, ]*\s*y\s*[, ]*\s*z"
    r"|"
    r"\bx\s*,\s*y\s*,\s*z\b"
    r"|"
    r"\bx\s+y\s+z\b"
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
_STAT_COORD_LEAF = re.compile(
    r"(?i)\b(z\s*max|zmax|z\s*mean|zmean|mm3|mm\^?3|"
    r"t-?value|p-?value|cluster|voxel|volume)\b"
)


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
        return round(float(text), 1)
    except ValueError:
        return None


def split_xyz_triplet(cell: str) -> tuple[float, float, float] | None:
    found = re.match(_COORD_DATA_TRIPLET, normalize_text(cell))
    if found is None:
        return None
    x = to_float(found.group("x"))
    y = to_float(found.group("y"))
    z = to_float(found.group("z"))
    if x is None or y is None or z is None:
        return None
    return (x, y, z)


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


_AXIS_SINGLE = re.compile(r"(?i)^[xyz]$")


def xyz_group_label_from_header_cells(
    header_cells: Sequence[HeaderCellDict | Any],
    group: tuple[int, int, int],
) -> str:
    """Build a readable label for one xyz group from structured header cells.

    Uses cells covering the group's first column and concatenates unique
    row-ordered raw cell texts, while skipping bare axis leaves (x/y/z).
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
        if not text or _AXIS_SINGLE.match(text):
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

    Cases:
    - separated x/y/z leaf cells
    - coordinate headers with explicit xyz text
    - coordinate headers without xyz text, including left/right subdivisions
    """
    candidates: list[tuple[int, int, int]] = []
    sorted_cells = sorted(
        header_cells,
        key=lambda cell: (
            int(_cell_value(cell, "row_index") or 0),
            int(_cell_value(cell, "col_index") or 0),
        ),
    )
    cells_by_row: dict[int, list[HeaderCellDict | Any]] = {}
    for cell in sorted_cells:
        row_index = int(_cell_value(cell, "row_index") or 0)
        cells_by_row.setdefault(row_index, []).append(cell)

    # Case 1: separated x/y/z cells.
    for row_cells in cells_by_row.values():
        axis_cells = [
            (int(_cell_value(cell, "col_index") or 0), _cell_text(cell).lower())
            for cell in row_cells
            if _AXIS_SINGLE.match(_cell_text(cell))
        ]
        axis_cells.sort(key=lambda item: item[0])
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
                candidates.append((col_index, y_col, z_col))
            index += 1

    # Case 2 and 3: coordinate headers with / without xyz.
    for cell in sorted_cells:
        text = _cell_text(cell)
        if not text or not is_coord_header(text):
            continue
        start, end = _cell_range(cell)
        width = end - start + 1
        has_xyz = bool(_COORD_HEAD_XYZ.search(text))
        if has_xyz:
            if width >= 3:
                candidates.append((start, start, start))
                candidates.append((start, start + 1, start + 2))
            else:
                candidates.append((start, start, start))
            continue

        if width == 3:
            candidates.append((start, start, start))
            candidates.append((start, start + 1, start + 2))
            continue
        if width < 3:
            candidates.append((start, start, start))
            continue

        # width > 3 and no explicit xyz in header text.
        window_cells = []
        for candidate in sorted_cells:
            c_start, c_end = _cell_range(candidate)
            if c_end < start or c_start > end:
                continue
            window_cells.append(candidate)
        side_starts: dict[str, int] = {}
        for candidate in window_cells:
            candidate_text = _cell_text(candidate)
            if not candidate_text:
                continue
            c_start, _ = _cell_range(candidate)
            if _HEADER_SIDE_LEFT.search(candidate_text) and "left" not in side_starts:
                side_starts["left"] = c_start
            if _HEADER_SIDE_RIGHT.search(candidate_text) and "right" not in side_starts:
                side_starts["right"] = c_start
        if side_starts:
            for side in ("left", "right"):
                if side not in side_starts:
                    continue
                side_start = side_starts[side]
                if side_start + 2 <= end:
                    candidates.append((side_start, side_start + 1, side_start + 2))
                candidates.append((side_start, side_start, side_start))
        else:
            candidates.append((start, start, start))
            if start + 2 <= end:
                candidates.append((start, start + 1, start + 2))
        # Also keep explicit local x/y/z leaves in this span when present.
        for row_cells in cells_by_row.values():
            local_axes = []
            for candidate in row_cells:
                c_start, _ = _cell_range(candidate)
                if c_start < start or c_start > end:
                    continue
                axis_text = _cell_text(candidate).lower()
                if _AXIS_SINGLE.match(axis_text):
                    local_axes.append((c_start, axis_text))
            local_axes.sort(key=lambda item: item[0])
            pointer = 0
            while pointer < len(local_axes):
                x_col, axis = local_axes[pointer]
                if axis != "x":
                    pointer += 1
                    continue
                y_col: int | None = None
                z_col: int | None = None
                for cursor in range(pointer + 1, len(local_axes)):
                    c_col, c_axis = local_axes[cursor]
                    if y_col is None and c_axis == "y" and c_col > x_col:
                        y_col = c_col
                    elif y_col is not None and c_axis == "z" and c_col > y_col:
                        z_col = c_col
                        break
                if y_col is not None and z_col is not None:
                    candidates.append((x_col, y_col, z_col))
                pointer += 1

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



def _header_side_label(header: str) -> str | None:
    """Return ``left``/``right`` for side-labelled coordinate headers."""
    normalized = normalize_text(header)
    if not normalized:
        return None
    if _HEADER_SIDE_LEFT.search(normalized):
        return "left"
    if _HEADER_SIDE_RIGHT.search(normalized):
        return "right"
    return None


def _group_side_label(
    headers: Sequence[str], group: tuple[int, int, int]
) -> str | None:
    """Return side label when all leaf headers in group agree on side."""
    side_labels: set[str] = set()
    for column_index in group:
        if column_index >= len(headers):
            return None
        side = _header_side_label(headers[column_index])
        if side is None:
            return None
        side_labels.add(side)
    if len(side_labels) == 1:
        return next(iter(side_labels))
    return None


def _group_looks_like_stat_triplet(
    headers: Sequence[str], group: tuple[int, int, int]
) -> bool:
    """True for stat/size leaves (zmax/zmean/mm3/t/p) that mimic xyz triplets."""
    print("headers: ", headers)
    stat_hits = 0
    for column_index in group:
        if column_index >= len(headers):
            return True
        header = normalize_text(headers[column_index])
        if _STAT_COORD_LEAF.search(header):
            stat_hits += 1
    print("Stats hit: ", stat_hits)
    return stat_hits >= 2


def xyz_group_hit_count(
    tbody_grid: Sequence[Sequence[str]], group: tuple[int, int, int]
) -> int:
    """Return number of rows where ``group`` yields a plausible coordinate."""
    return sum(1 for row in tbody_grid if extract_xyz_from_cells(row, group) is not None)


def _candidate_header_score(
    headers: Sequence[str], candidate: tuple[int, int, int]
) -> int:
    """Header-only preference: left/right first, coord-like no-xyz next."""
    if _group_looks_like_stat_triplet(headers, candidate):
        return -100
    score = 0
    if candidate[0] != candidate[2]:
        score += 2
    side = _group_side_label(headers, candidate)
    if side is not None:
        score += 6
    texts = [
        normalize_text(headers[index]) if index < len(headers) else ""
        for index in candidate
    ]
    coord_hits = sum(1 for text in texts if re.search(r"(?i)coord|mni|talairach|\btal\b", text))
    xyz_hits = sum(1 for text in texts if _COORD_HEAD_XYZ.search(text))
    if coord_hits >= 2 and xyz_hits == 0:
        score += 3
    if xyz_hits > 0:
        score -= 1
    return score


def _overlaps(candidate: tuple[int, int, int], picked: tuple[int, int, int]) -> bool:
    return bool(set(candidate) & set(picked))


def select_xyz_groups_from_candidates(
    headers: Sequence[str],
    *,
    tbody_grid: Sequence[Sequence[str]],
    candidates: Sequence[tuple[int, int, int]],
    min_hit_count: int = 1,
    min_hit_ratio: float = 0.05,
) -> list[tuple[int, int, int]]:
    """Validate and select final xyz groups from header-derived candidates."""
    if not candidates:
        return []
    eligible_rows = sum(1 for row in tbody_grid if any(normalize_text(cell) for cell in row))
    print("eligible_rows: ", eligible_rows)
    if eligible_rows == 0:
        return []
    ranked: list[tuple[float, int, int, tuple[int, int, int]]] = []
    for candidate in candidates:
        hit_count = xyz_group_hit_count(tbody_grid, candidate)
        hit_ratio = hit_count / eligible_rows
        print(f"hit_ratio for {candidate}: {hit_ratio}")
        if hit_count < min_hit_count or hit_ratio < min_hit_ratio:
            continue
        header_score = _candidate_header_score(headers, candidate)
        print(f"header_score for {candidate}: {header_score}")
        if header_score < 0:
            continue
        ranked.append((hit_ratio, hit_count, header_score, candidate))
    if not ranked:
        return []
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3][0]))

    # Keep left/right pair together when both are valid.
    side_best: dict[str, tuple[float, int, int, tuple[int, int, int]]] = {}
    for record in ranked:
        side = _group_side_label(headers, record[3])
        if side is not None and side not in side_best:
            side_best[side] = record
    selected: list[tuple[int, int, int]] = []
    if "left" in side_best and "right" in side_best:
        selected.extend(
            sorted(
                [side_best["left"][3], side_best["right"][3]],
                key=lambda group: group[0],
            )
        )
    for _ratio, _hits, _score, candidate in ranked:
        if candidate in selected:
            continue
        if any(_overlaps(candidate, picked) for picked in selected):
            continue
        selected.append(candidate)
    return selected


_NON_COORD_LEAF = re.compile(
    r"(?i)\b(voxel|voxels|size|volume|cluster|t-?value|z-?value|p-?value|max\s*z)\b"
)


def _group_looks_like_non_coord(
    headers: Sequence[str], group: tuple[int, int, int]
) -> bool:
    """Reject triplets that clearly include voxel/stat columns as an axis."""
    for column_index, axis in zip(group, "xyz"):
        if column_index >= len(headers):
            return True
        header = headers[column_index]
        # e.g. "Size in voxels z" — has axis letter but is not a coordinate
        if _NON_COORD_LEAF.search(header) and not re.search(
            r"(?i)coord|mni|talairach|\btal\b", header
        ):
            return True
        # Bare "Max z" / "Peak z Value" as the z column of a fake triplet
        if axis == "z" and re.search(r"(?i)\b(max|peak)\s*z\b", header):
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


def extract_xyz_from_cells(
    cells: Sequence[str],
    xyz_group: tuple[int, int, int],
) -> tuple[float, float, float] | None:
    """Extract x,y,z from a row given one (x,y,z) column-index group.

    If all three indices are equal, treat that cell as an x,y,z triplet string.
    """
    xi, yi, zi = xyz_group
    if xi == yi == zi:
        if xi >= len(cells):
            return None
        coord = split_xyz_triplet(cells[xi])
    else:
        if max(xi, yi, zi) >= len(cells):
            return None
        x = to_float(cells[xi])
        y = to_float(cells[yi])
        z = to_float(cells[zi])
        if x is None or y is None or z is None:
            return None
        coord = (x, y, z)
    if coord is None or not is_plausible_brain_coord(coord):
        return None
    return coord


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
        _add(extract_xyz_from_cells(cell_list, group))

    # Only scan numeric runs when header groups produced nothing
    # if not found:
    #     print("No xyz groups found, scanning numeric runs")
    #     for i in range(len(cell_list) - 2):
    #         x = to_float(cell_list[i])
    #         y = to_float(cell_list[i + 1])
    #         z = to_float(cell_list[i + 2])
    #         if x is None or y is None or z is None:
    #             continue
    #         coord = (x, y, z)
    #         if is_plausible_brain_coord(coord):
    #             _add(coord)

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
    if xi >= len(headers):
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
    return False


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


