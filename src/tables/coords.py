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
    r"(?i)\b(compar|contrast|condition|functional)\b"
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
    if not groups:
        return None
    scored: list[tuple[int, tuple[int, int, int]]] = []
    for g in groups:
        score = 0
        if g[0] != g[2]:
            score += 10
            for idx, axis in zip(g, "xyz"):
                if re.search(rf"\b{axis}\b", headers[idx], re.I):
                    score += 3
        scored.append((score, g))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def find_comparison_column(headers: Sequence[str]) -> int | None:
    for i, h in enumerate(headers):
        if _COMPARISON_HEADER.search(normalize_text(h)):
            return i
    return None


def detect_coordinate_space(*texts: str | None) -> str:
    blob = " ".join(normalize_text(t) for t in texts if t)
    if _COORD_SPACE_MNI.search(blob):
        return "MNI"
    if _COORD_SPACE_TAL.search(blob):
        return "Talairach"
    return "unknown"


def extract_xyz_from_cells(
    cells: Sequence[str],
    xyz_cols: tuple[int, int, int],
) -> tuple[float, float, float] | None:
    """Extract x,y,z from a row given column indices.

    If all three indices are equal, treat that cell as an x,y,z triplet string.
    """
    xi, yi, zi = xyz_cols
    if xi == yi == zi:
        if xi >= len(cells):
            return None
        return split_xyz_triplet(cells[xi])

    if max(xi, yi, zi) >= len(cells):
        return None
    x = to_float(cells[xi])
    y = to_float(cells[yi])
    z = to_float(cells[zi])
    if x is None or y is None or z is None:
        return None
    return (x, y, z)


def slugify(label: str | None, *, fallback: str = "default") -> str:
    if not label:
        return fallback
    text = normalize_text(label).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text or fallback
