"""Classify table banners as contrast labels vs grouping chrome."""

from __future__ import annotations

from enum import Enum
import re

from src.tables.coords import normalize_text


class BannerKind(str, Enum):
    CONTRAST = "contrast"
    ANATOMY = "anatomy"
    HEMISPHERE = "hemisphere"
    SIGN_TAIL = "sign_tail"
    LETTERED = "lettered"
    CLUSTER = "cluster"
    OTHER = "other"
    EMPTY = "empty"


_CONTRAST_OPERATOR = re.compile(
    r"(?:>|<|≥|≤|>=|<=|vs\.?|versus|\bminus\b|\bcontrasted\b)", re.I
)
_STATS_CLAUSE = re.compile(
    r"(?i)(?:,\s*)?(?:"
    r"(?:^|[\s,;])p\s*[<>=]\s*\S+"
    r"|(?:^|[\s,;])k\s*[<>=]\s*\S+"
    r"|(?:^|[\s,;])df\s*=\s*\S+"
    r")"
)
_ANATOMY = re.compile(
    r"(?i)\b("
    r"gyrus|gyri|cortex|lobe|lobule|precuneus|cuneus|insula|putamen|"
    r"caudate|thalamus|cerebellum|hippocampus|amygdala|sulcus|"
    r"temporal|frontal|parietal|occipital|cingulate|premotor|"
    r"sma|sii|fef"
    r")\b"
)
_REGION_ABBREV = re.compile(
    r"(?i)^(sma|sii|fef|m1|s1|s2|ba\d{1,2})a?$"
)
_HEMISPHERE = re.compile(
    r"(?i)^\(?\s*(left|right|l|r)\s+hemispheres?\s*\)?$"
)
_SIGN_TAIL = re.compile(
    r"(?i)^(positive|negative)\s+"
    r"(correlations?|activations?|deactivations?|effects?|responses?)$"
)
_LETTERED = re.compile(r"(?i)^\(?\s*[a-h]\s*\)?\.?$")
_CLUSTER = re.compile(r"(?i)^clusters?\s*\d+$")
_LETTER_ID = re.compile(r"(?i)([a-h])")
_IGNORED_LEAF_KINDS = {
    BannerKind.ANATOMY,
    BannerKind.HEMISPHERE,
    BannerKind.SIGN_TAIL,
    BannerKind.CLUSTER,
    BannerKind.EMPTY,
}


def _strip_stats_clauses(text: str) -> str:
    stripped = _STATS_CLAUSE.sub("", text)
    stripped = re.sub(r"\s+,", ",", stripped)
    stripped = re.sub(r"[,\s]+$", "", stripped)
    return normalize_text(stripped)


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
    if _HEMISPHERE.match(label):
        return BannerKind.HEMISPHERE
    if _SIGN_TAIL.match(label):
        return BannerKind.SIGN_TAIL
    if _CLUSTER.match(label):
        return BannerKind.CLUSTER

    without_stats = _strip_stats_clauses(label)
    if _CONTRAST_OPERATOR.search(without_stats):
        return BannerKind.CONTRAST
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
    """
    if not caption or not letter:
        return None
    pattern = re.compile(
        rf"(?is)\(\s*{re.escape(letter)}\s*\)\s*(.+?)"
        rf"(?=\(\s*[a-h]\s*\)|$)"
    )
    matched = pattern.search(caption)
    if matched is None:
        return None
    return normalize_text(matched.group(1)).rstrip(" .")


def is_chrome_label(text: str | None) -> bool:
    """True when the label must not be used as a contrast name."""
    return classify_banner_label(text) in {
        BannerKind.ANATOMY,
        BannerKind.HEMISPHERE,
        BannerKind.SIGN_TAIL,
        BannerKind.LETTERED,
        BannerKind.CLUSTER,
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
    return normalize_text(text) or None
