"""Decide whether table coordinates are activation peaks."""

from __future__ import annotations

import re

from src.tables.label_patterns import CONTRAST_OPERATOR

_INSTRUMENT = re.compile(r"(?i)\b(optodes?|source\s+and\s+detector|fnirs)\b")
# Caption says the listed coordinates ARE the ROIs, seeds, or atlas nodes.
# "et al." is not a sentence boundary, so "Coordinates ... et al. ... seed" still matches.
_ROI_CATALOG_CAPTION = re.compile(
    r"(?i)\b(?:list|table|coordinates?|coordinations?|locations?|"
    r"cent(?:er|re)s?|centroids?|definitions?)\b"
    r"(?:[^.]|et\s+al\.){0,180}?"
    r"\b(?:rois?|regions?\s+of\s+interest|seeds?|nodes?|spheres?|"
    r"atlas|aal|dosenbach)\b"
)
_PEAK = re.compile(
    r"(?i)\b(peak\s+(activat\w*|voxels?|coordinates?)|t-?values?|z[-\s]?scores?|"
    r"cluster\s+sizes?|greater\s+activation|covar\w+|regress\w+|correlat\w+)\b"
)
# A statistical outcome. "Clusters used as ROIs" is a catalog; "clusters
# showing" an effect is the result map. Matching is enough even when the
# same caption also names the seed, ROI, or atlas the analysis used.
_RESULT = re.compile(
    r"(?i)\b("
    r"local\s+maxima|"
    r"clusters?\s+showing|"
    r"significantly\s+(?:reduced|stronger|lower|higher|greater|increased)|"
    r"significant\s+(?:association|change|statistical\s+contrast)|"
    r"statistically\s+significant|"
    r"activation\s+coordinates|"
    r"peak\s+activity|"
    r"activity\s+peak|"
    r"roi\s+peaks|"
    r"peak\s+rois|"
    r"peak\s+\w+\s+coordinates|"
    r"z-?values?|"
    r"vlsm|"
    r"voxel-?wise|"
    r"effects\s+of\s+interest|"
    r"selected\s+from\s+the\s+activation"
    r")\b"
)

ACTIVATION_PEAK = "activation_peak"
ROI_CATALOG = "roi_catalog"
INSTRUMENT_GEOMETRY = "instrument_geometry"


def classify_target_role(
    caption: str | None,
    table_notes: str | None,
    block_labels: dict | None,
) -> str:
    """Classify a table as peaks, an ROI catalog, or instrument locations.

    Args:
        caption (str | None): Table caption.
        table_notes (str | None): Footnotes.
        block_labels (dict | None): Outer and inner labels for one block.

    Returns:
        str: ``activation_peak``, ``roi_catalog``, or ``instrument_geometry``.
        A contrast label, a peak statistic, or result wording keeps the table
        as peaks. Result wording is the outcome of a statistical map, such as
        local maxima or clusters showing an effect, even when the caption also
        names a seed, an ROI, or an atlas. A caption that only locates those
        regions stays a catalog. A footnote that merely mentions regions of
        interest does not.
    """
    caption_text = caption or ""
    notes_text = table_notes or ""
    if _INSTRUMENT.search(caption_text):
        return INSTRUMENT_GEOMETRY
    labels = block_labels or {}
    label_text = f"{labels.get('outer') or ''} {labels.get('inner') or ''}"
    described = f"{caption_text} {notes_text}"
    if (
        CONTRAST_OPERATOR.search(label_text)
        or _PEAK.search(described)
        or _RESULT.search(described)
    ):
        return ACTIVATION_PEAK
    if _ROI_CATALOG_CAPTION.search(caption_text):
        return ROI_CATALOG
    return ACTIVATION_PEAK


def partition_by_target_role(
    records: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Split rows into training peaks and non-peak coordinate tables.

    Args:
        records (list[dict]): Parsed or text rows with captions and labels.

    Returns:
        tuple[list[dict], list[dict]]: Peak rows, then ROI and instrument rows.
        Each row's ``target_role`` is set.
    """
    peaks: list[dict] = []
    nonpeaks: list[dict] = []
    for record in records:
        # Recompute every time. A stored role is the previous decision and
        # would keep a result table out after the wording rule changes.
        role = classify_target_role(
            record.get("caption"),
            record.get("table_notes"),
            record.get("block_labels") or {},
        )
        updated = dict(record)
        updated["target_role"] = role
        if role == ACTIVATION_PEAK:
            peaks.append(updated)
        else:
            nonpeaks.append(updated)
    return peaks, nonpeaks
