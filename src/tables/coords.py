"""Coordinate cell normalization and column detection (pubget-inspired)."""

from __future__ import annotations

import re
from typing import Sequence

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


def prefer_xyz_group(
    headers: Sequence[str], groups: list[tuple[int, int, int]]
) -> tuple[int, int, int] | None:
    ranked = score_xyz_groups(headers, groups)
    return ranked[0] if ranked else None


def score_xyz_groups(
    headers: Sequence[str], groups: list[tuple[int, int, int]]
) -> list[tuple[int, int, int]]:
    """Rank xyz groups; prefer coordinate/MNI/Talairach parents over bare x,y,z."""
    if not groups:
        return []
    scored: list[tuple[int, tuple[int, int, int], int]] = []
    for group in groups:
        if _group_looks_like_non_coord(headers, group):
            continue
        score = 0
        coord_hits = 0
        if group[0] != group[2]:
            score += 10
            for column_index, axis in zip(group, "xyz"):
                header = headers[column_index] if column_index < len(headers) else ""
                if re.search(rf"\b{axis}\b", header, re.I):
                    score += 1
                if re.search(r"(?i)coord|mni|talairach|\btal\b", header):
                    coord_hits += 1
                    score += 6
            # Misaligned thead: x/y/z glued onto Area/Side/Cluster
            if coord_hits == 0:
                anatomyish = 0
                for column_index in group:
                    header = (
                        headers[column_index] if column_index < len(headers) else ""
                    )
                    if re.search(
                        r"(?i)\b(area|region|cluster|size|side|left|right|"
                        r"hemisphere)\b",
                        header,
                    ):
                        anatomyish += 1
                if anatomyish >= 2:
                    score -= 25
        else:
            score += 5
            header = headers[group[0]] if group[0] < len(headers) else ""
            if re.search(r"(?i)coord|mni|talairach|\btal\b", header):
                coord_hits = 1
                score += 6
        scored.append((score, group, coord_hits))
    scored.sort(key=lambda item: item[0], reverse=True)
    ranked = [group for score, group, _ in scored if score > 0]
    # Keep all plausible groups (e.g. Right hand + Left hand). Drop only
    # negatively scored misaligned Area/Side/Cluster triplets.
    return ranked or [group for _, group, _ in scored]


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


