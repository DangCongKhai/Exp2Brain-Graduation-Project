"""IBC versus HCP reliability used to select the above-mean contrast subset."""

from __future__ import annotations

import numpy as np

from src.benchmark.metrics import dice_auc
from src.benchmark.schemas import ContrastRegistryEntry, ReliabilityRow


def select_above_mean(scores_by_contrast: dict[str, float]) -> set[str]:
    """Return contrast ids whose score is strictly above the mean.

    Args:
        scores_by_contrast (dict[str, float]): Reliability Dice AUC by contrast id.

    Returns:
        set[str]: Contrast ids in the reliable subset. Empty when no scores exist.
    """
    if not scores_by_contrast:
        return set()
    mean_score = float(np.mean(list(scores_by_contrast.values())))
    return {
        contrast_id
        for contrast_id, score in scores_by_contrast.items()
        if score > mean_score
    }


def reliability_rows(
    entries: list[ContrastRegistryEntry],
    ibc_maps: dict[str, np.ndarray],
    hcp_maps: dict[str, np.ndarray],
    brain_mask: np.ndarray,
) -> list[ReliabilityRow]:
    """Score IBC group maps against HCP targets and mark the reliable subset.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        ibc_maps (dict[str, np.ndarray]): Cropped IBC group map by contrast id.
        hcp_maps (dict[str, np.ndarray]): Cropped HCP map by contrast id.
        brain_mask (np.ndarray): Shared brain mask.

    Returns:
        list[ReliabilityRow]: One row per contrast that has both maps.
    """
    scores: dict[str, float] = {}
    queries: dict[str, str] = {}
    for entry in entries:
        if entry.contrast_id not in ibc_maps or entry.contrast_id not in hcp_maps:
            continue
        scores[entry.contrast_id] = dice_auc(
            ibc_maps[entry.contrast_id],
            hcp_maps[entry.contrast_id],
            brain_mask,
        )
        queries[entry.contrast_id] = entry.query_text
    reliable_ids = select_above_mean(scores)
    return [
        ReliabilityRow(
            contrast_id=contrast_id,
            query_text=queries[contrast_id],
            dice_auc=score,
            reliable=contrast_id in reliable_ids,
        )
        for contrast_id, score in scores.items()
    ]
