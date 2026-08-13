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

_COORD_HEAD_TRIPLET = _TRIPLET.format(
    x_pat="x", y_pat="y", z_pat="z", prefix=".*?", postfix=".*"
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

# Used only when checking separate x/y/z leaf headers (pubget includes "location")
_COORD_HEAD_NAME_LOOSE = r"""(?ix)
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
    location)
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

_COMPARISON_HEADER = re.compile(
    r"(?i)\b(comparisons?|contrasts?|conditions?|protocols?|functional)\b"
)

_FIELD_STRENGTH = re.compile(r"(?i)\b(\d+(?:\.\d+)?\s*T)\b")
_AXIS_SUFFIX = re.compile(r"(?i)\s*[xyz]\s*$")
_CONTRAST_IN_LABEL = re.compile(
    r"(?:>|≥|<=|vs\.?|versus|\bminus\b|–|-)", re.I
)

_COORD_SPACE_MNI = re.compile(r"(?i)\bmni\b")
_COORD_SPACE_TAL = re.compile(r"(?i)talairach|\btal\b")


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
    t = normalize_text(text)
    return bool(
        re.match(_COORD_HEAD_TRIPLET, t) or re.match(_COORD_HEAD_NAME, t)
    )


def is_xyz_triplet_headers(cols: Sequence[str]) -> bool:
    if len(cols) < 3:
        return False
    a, b, c = (normalize_text(x) for x in cols[:3])
    if (
        re.search(r"\bx\b", a, re.I)
        and re.search(r"\by\b", b, re.I)
        and re.search(r"\bz\b", c, re.I)
    ):
        return True
    if (
        re.match(_COORD_HEAD_NAME_LOOSE, a)
        and re.match(_COORD_HEAD_NAME_LOOSE, b)
        and re.match(_COORD_HEAD_NAME_LOOSE, c)
        and not re.search(r"\bx\b", b, re.I)
    ):
        return True
    return False


def find_xyz_column_groups(headers: Sequence[str]) -> list[tuple[int, int, int]]:
    found: list[tuple[int, int, int]] = []
    pos = 0
    while pos < len(headers) - 2:
        if is_xyz_triplet_headers(headers[pos : pos + 3]):
            found.append((pos, pos + 1, pos + 2))
            pos += 3
        elif is_coord_header(headers[pos]) and not re.search(
            r"\b[xyz]\b", headers[pos], re.I
        ):
            # Combined "coordinates" / Talairach column without separate x/y/z leaves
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
    """Rank xyz groups; drop groups whose leaf headers look like stats/voxels."""
    if not groups:
        return []
    scored: list[tuple[int, tuple[int, int, int]]] = []
    for g in groups:
        if _group_looks_like_non_coord(headers, g):
            continue
        score = 0
        if g[0] != g[2]:
            score += 10
            for idx, axis in zip(g, "xyz"):
                h = headers[idx] if idx < len(headers) else ""
                if re.search(rf"\b{axis}\b", h, re.I):
                    score += 3
                if re.search(r"(?i)coord|mni|talairach|\btal\b", h):
                    score += 2
        else:
            score += 5
        scored.append((score, g))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [g for _, g in scored]


_NON_COORD_LEAF = re.compile(
    r"(?i)\b(voxel|voxels|size|volume|cluster|t-?value|z-?value|p-?value|max\s*z)\b"
)


def _group_looks_like_non_coord(
    headers: Sequence[str], group: tuple[int, int, int]
) -> bool:
    """Reject triplets that clearly include voxel/stat columns as an axis."""
    for idx, axis in zip(group, "xyz"):
        if idx >= len(headers):
            return True
        h = headers[idx]
        # e.g. "Size in voxels z" — has axis letter but is not a coordinate
        if _NON_COORD_LEAF.search(h) and not re.search(
            r"(?i)coord|mni|talairach|\btal\b", h
        ):
            return True
        # Bare "Max z" / "Peak z Value" as the z column of a fake triplet
        if axis == "z" and re.search(r"(?i)\b(max|peak)\s*z\b", h):
            if not re.search(r"(?i)coord|mni|talairach", h):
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


def extract_all_xyz_from_cells(
    cells: Sequence[str],
    xyz_groups: Sequence[tuple[int, int, int]],
    *,
    n_cols: int | None = None,
) -> list[tuple[float, float, float]]:
    """Extract peaks from every xyz column group, with ragged-row padding."""
    cell_list = list(cells)
    # Missing leading Region cells → left-pad to header width
    if n_cols is not None and 0 < len(cell_list) < n_cols:
        cell_list = [""] * (n_cols - len(cell_list)) + cell_list

    found: list[tuple[float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()

    def _add(coord: tuple[float, float, float] | None) -> None:
        if coord is None or coord in seen:
            return
        seen.add(coord)
        found.append(coord)

    for group in xyz_groups:
        _add(extract_xyz_from_cells(cell_list, group))

    for cell in cell_list:
        _add(split_xyz_triplet(cell))

    # Only scan numeric runs when header groups produced nothing
    if not found:
        for i in range(len(cell_list) - 2):
            x = to_float(cell_list[i])
            y = to_float(cell_list[i + 1])
            z = to_float(cell_list[i + 2])
            if x is None or y is None or z is None:
                continue
            coord = (x, y, z)
            if is_plausible_brain_coord(coord):
                _add(coord)

    return found


def find_comparison_column(headers: Sequence[str]) -> int | None:
    for i, h in enumerate(headers):
        if _COMPARISON_HEADER.search(normalize_text(h)):
            return i
    return None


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


def header_group_looks_like_contrast(stem: str) -> bool:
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
    blob = " ".join(normalize_text(t) for t in texts if t)
    if _COORD_SPACE_MNI.search(blob):
        return "MNI"
    if _COORD_SPACE_TAL.search(blob):
        return "Talairach"
    return "unknown"


def slugify(label: str | None, *, fallback: str = "default") -> str:
    if not label:
        return fallback
    text = normalize_text(label).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text or fallback


