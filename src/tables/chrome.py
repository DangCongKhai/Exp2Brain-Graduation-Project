"""Classify table banners as contrast labels vs grouping chrome."""

from __future__ import annotations

from enum import Enum
import re

from src.tables.coords import normalize_text
from src.tables.label_patterns import (
    ANATOMY as _ANATOMY,
    CLUSTER as _CLUSTER,
    CONTRAST_OPERATOR as _CONTRAST_OPERATOR,
    HEMISPHERE as _HEMISPHERE,
    LETTERED as _LETTERED,
    LETTER_ID as _LETTER_ID,
    MIDLINE as _MIDLINE,
    REGION_ABBREV as _REGION_ABBREV,
    SIGN_TAIL as _SIGN_TAIL,
    STATISTIC_CELL as _STATISTIC_CELL,
    strip_stats_clauses,
)


class BannerKind(str, Enum):
    CONTRAST = "contrast"
    ANATOMY = "anatomy"
    HEMISPHERE = "hemisphere"
    SIGN_TAIL = "sign_tail"
    LETTERED = "lettered"
    CLUSTER = "cluster"
    STATISTIC = "statistic"
    OTHER = "other"
    EMPTY = "empty"


_IGNORED_LEAF_KINDS = {
    BannerKind.ANATOMY,
    BannerKind.HEMISPHERE,
    BannerKind.CLUSTER,
    BannerKind.STATISTIC,
    BannerKind.EMPTY,
}


def classify_banner_label(text: str | None) -> BannerKind:
    """Return how a banner/inner label should be treated for leaf identity.

    Args:
        text (str | None): Outer or inner block label.

    Returns:
        BannerKind: Contrast, chrome family, named-other, or empty.
    """
    label = normalize_text(text)
    if not label:
        return BannerKind.EMPTY
    if _LETTERED.match(label):
        return BannerKind.LETTERED
    if _HEMISPHERE.match(label) or _MIDLINE.search(label):
        return BannerKind.HEMISPHERE
    if _CLUSTER.match(label):
        return BannerKind.CLUSTER
    if _STATISTIC_CELL.match(label):
        return BannerKind.STATISTIC

    without_stats = strip_stats_clauses(label)
    if _CONTRAST_OPERATOR.search(without_stats):
        return BannerKind.CONTRAST
    if _SIGN_TAIL.search(label):
        return BannerKind.SIGN_TAIL
    if _REGION_ABBREV.match(label) or _ANATOMY.search(label):
        return BannerKind.ANATOMY
    return BannerKind.OTHER


def letter_id(text: str | None) -> str:
    matched = _LETTER_ID.search(normalize_text(text) or "")
    return matched.group(1).lower() if matched else ""


def caption_clause_for_letter(caption: str, letter: str) -> str | None:
    """Pull the '(a) …' / '(b) …' sentence for a lettered banner.

    Args:
        caption (str): Table caption that may enumerate lettered analyses.
        letter (str): Single letter such as ``a`` or ``b``.

    Returns:
        str | None: Normalized clause text, or None if not found.
        
    Example:
        "(a) Positive regression with age. (b) Negative regression with age."
        For letter='a' returns "Positive regression with age"
    """
    if not caption or not letter:
        return None
    # Match: (a) <captured text> until next (b)/(c)/etc or end
    # Example: (a) Positive regression…. (b) Negative…
    _LETTERED_CAPTION_CLAUSE = re.compile(
        rf"(?is)\(\s*{re.escape(letter)}\s*\)\s*(.+?)"
        rf"(?=\(\s*[a-h]\s*\)|$)"
    )
    matched = _LETTERED_CAPTION_CLAUSE.search(caption)
    if matched is None:
        return None
    return normalize_text(matched.group(1)).rstrip(" .")


def is_chrome_label(text: str | None) -> bool:
    """True when the label must not be used as a contrast name."""
    return classify_banner_label(text) in {
        BannerKind.ANATOMY,
        BannerKind.HEMISPHERE,
        BannerKind.LETTERED,
        BannerKind.CLUSTER,
        BannerKind.STATISTIC,
        BannerKind.EMPTY,
    }


def resolve_leaf_label(text: str | None, caption: str | None = None) -> str | None:
    """Return a leaf-identity label, or None to ignore grouping chrome.

    Lettered ``a.`` / ``b.`` banners become the matching caption clause when
    present, so two analyses stay two leaves.

    Args:
        text (str | None): Banner or comparison-cell text.
        caption (str | None): Table caption, used for lettered banners.

    Returns:
        str | None: Label that may define a leaf, or None.
    """
    kind = classify_banner_label(text)
    if kind in _IGNORED_LEAF_KINDS:
        return None
    if kind == BannerKind.LETTERED:
        clause = caption_clause_for_letter(caption or "", letter_id(text))
        return clause or normalize_text(text) or None
    from src.tables.classify import looks_like_map_label

    if looks_like_map_label(text):
        return normalize_text(text) or None
    return None


_COMPARISON_COLUMN_HEADER = re.compile(
    r"(?i)^(contrasts?|comparisons?|conditions?|protocols?)$"
)
_ANATOMY_FOOTNOTE_SUFFIX = re.compile(
    r"(?i)\b("
    r"gyrus|gyri|cortical|subcortical|sub-cortical|cortex|lobe|lobule|precuneus|cuneus|insula|putamen|"
    r"pallidum|pallidus|tectum|globus|caudate|thalamus|cerebellum|hippocampus|amygdala|sulcus|"
    r"temporal|frontal|prefrontal|lateral|parietal|occipital|cingulate|premotor|angular|"
    r"sma|sii|fef"
    r")[a-z]\b"
)
# Hemisphere plus a short region name, e.g. "Right dACC" or "Left Cuneus".
# These are anatomy rows, not contrast leaves.
_HEMISPHERE_SHORT_REGION = re.compile(
    r"(?i)^(left|right|lh|rh)\s+[A-Za-z][A-Za-z0-9+\-]{1,12}$"
)


def resolve_comparison_cell_label(
    text: str | None, caption: str | None = None
) -> str | None:
    """Leaf label for a Contrast/Protocols column cell.

    Named conditions without operators (``Training``) count as leaves here.
    Anatomy/hemisphere chrome and the column header word itself do not.

    Args:
        text (str | None): Cell text from the comparison column.
        caption (str | None): Table caption, used for lettered banners.

    Returns:
        str | None: Leaf identity, or None to skip grouping.
    """
    resolved = resolve_leaf_label(text, caption)
    if resolved:
        return resolved
    if classify_banner_label(text) != BannerKind.OTHER:
        return None
    normalized = normalize_text(text)
    if not normalized or _COMPARISON_COLUMN_HEADER.match(normalized):
        return None
    # Some papers append footnote letters to anatomy labels (e.g., "gyrusa").
    # Keep these as region chrome, not map-identity leaves.
    if _ANATOMY_FOOTNOTE_SUFFIX.search(normalized):
        return None
    if _HEMISPHERE_SHORT_REGION.match(normalized):
        return None
    return normalized
