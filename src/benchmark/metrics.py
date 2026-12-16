"""Top-k Dice AUC and related external-benchmark scores."""

from __future__ import annotations

import numpy as np

DICE_FRACTIONS = np.round(np.arange(0.05, 0.301, 0.01), 2)


def brain_voxel_indices(brain_mask: np.ndarray) -> np.ndarray:
    """Return flat indices of voxels inside the brain mask."""
    return np.flatnonzero(np.asarray(brain_mask).reshape(-1) > 0)


def top_k_binary_mask(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """Keep the top fraction of masked voxels by signed intensity.

    Args:
        volume (np.ndarray): Continuous map, same shape as ``brain_mask``.
        brain_mask (np.ndarray): Brain voxels are ``> 0``.
        fraction (float): Fraction of in-mask voxels to keep, in ``(0, 1]``.

    Returns:
        np.ndarray: Boolean mask of the selected voxels.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    flat = np.asarray(volume, dtype=np.float64).reshape(-1)
    kept = brain_voxel_indices(brain_mask)
    selected = np.zeros(flat.shape, dtype=bool)
    if kept.size == 0:
        return selected.reshape(volume.shape)
    scores = flat[kept]
    n_keep = max(1, int(round(float(fraction) * kept.size)))
    n_keep = min(n_keep, kept.size)
    if n_keep == kept.size:
        chosen = kept
    else:
        partial = np.argpartition(scores, -n_keep)[-n_keep:]
        chosen = kept[partial]
    selected[chosen] = True
    return selected.reshape(volume.shape)


def overlap_label_volume(
    prediction: np.ndarray,
    target: np.ndarray,
    brain_mask: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """Label top-k overlap for a red/blue/yellow display.

    Args:
        prediction (np.ndarray): Predicted map.
        target (np.ndarray): Ground-truth map.
        brain_mask (np.ndarray): Shared brain mask.
        fraction (float): Top-k fraction in ``(0, 1]``.

    Returns:
        np.ndarray: ``1`` target only, ``2`` prediction only, ``3`` overlap, else ``0``.
    """
    prediction_mask = top_k_binary_mask(prediction, brain_mask, fraction)
    target_mask = top_k_binary_mask(target, brain_mask, fraction)
    labels = np.zeros(np.asarray(prediction).shape, dtype=np.float32)
    labels[np.logical_and(target_mask, ~prediction_mask)] = 1.0
    labels[np.logical_and(prediction_mask, ~target_mask)] = 2.0
    labels[np.logical_and(prediction_mask, target_mask)] = 3.0
    return labels


def dice_coefficient(prediction_mask: np.ndarray, target_mask: np.ndarray) -> float:
    """Dice overlap of two boolean masks."""
    prediction = np.asarray(prediction_mask, dtype=bool)
    target = np.asarray(target_mask, dtype=bool)
    intersection = np.logical_and(prediction, target).sum()
    denominator = int(prediction.sum()) + int(target.sum())
    if denominator == 0:
        return 0.0
    return float(2.0 * intersection / denominator)


def dice_at_fractions(
    prediction: np.ndarray,
    target: np.ndarray,
    brain_mask: np.ndarray,
    fractions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dice scores at each top-k fraction.

    Args:
        prediction (np.ndarray): Predicted map.
        target (np.ndarray): Ground-truth map.
        brain_mask (np.ndarray): Shared brain mask.
        fractions (np.ndarray | None): Fractions to evaluate. Defaults to 5%–30%.

    Returns:
        tuple: Fraction grid and Dice score at each fraction.
    """
    fraction_grid = DICE_FRACTIONS if fractions is None else np.asarray(fractions, dtype=np.float64)
    scores = np.array(
        [
            dice_coefficient(
                top_k_binary_mask(prediction, brain_mask, float(fraction)),
                top_k_binary_mask(target, brain_mask, float(fraction)),
            )
            for fraction in fraction_grid
        ],
        dtype=np.float64,
    )
    return fraction_grid, scores


def dice_auc(
    prediction: np.ndarray,
    target: np.ndarray,
    brain_mask: np.ndarray,
    fractions: np.ndarray | None = None,
) -> float:
    """Integrate Dice from 5% to 30% with the trapezoid rule.

    Args:
        prediction (np.ndarray): Predicted map.
        target (np.ndarray): Ground-truth map.
        brain_mask (np.ndarray): Shared brain mask.
        fractions (np.ndarray | None): Fraction grid. Defaults to 5%–30% by 1%.

    Returns:
        float: Area under the Dice curve. A perfect overlap scores ``0.25``.
    """
    fraction_grid, scores = dice_at_fractions(prediction, target, brain_mask, fractions)
    integrate = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(integrate(scores, fraction_grid))


def masked_pearson(prediction: np.ndarray, target: np.ndarray, brain_mask: np.ndarray) -> float | None:
    """Pearson correlation inside the brain mask.

    Args:
        prediction (np.ndarray): Predicted map.
        target (np.ndarray): Ground-truth map.
        brain_mask (np.ndarray): Shared brain mask.

    Returns:
        float | None: Correlation, or ``None`` when it is undefined.
    """
    kept = brain_voxel_indices(brain_mask)
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)[kept]
    tgt = np.asarray(target, dtype=np.float64).reshape(-1)[kept]
    pred = pred - pred.mean()
    tgt = tgt - tgt.mean()
    denominator = np.linalg.norm(pred) * np.linalg.norm(tgt)
    if not np.isfinite(denominator) or denominator <= 1e-8:
        return None
    correlation = float(np.dot(pred, tgt) / denominator)
    if not np.isfinite(correlation):
        return None
    return correlation


def flatten_masked_volumes(volumes: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    """Stack maps as ``(n_maps, n_brain_voxels)``."""
    stacked = np.asarray(volumes, dtype=np.float64)
    if stacked.ndim == volumes.ndim and stacked.shape[1:] != np.asarray(brain_mask).shape:
        stacked = stacked.reshape(stacked.shape[0], *np.asarray(brain_mask).shape)
    flat = stacked.reshape(stacked.shape[0], -1)
    return flat[:, brain_voxel_indices(brain_mask)]


def correlation_matrix(predictions: np.ndarray, targets: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    """Pearson ``corr(prediction_i, target_j)`` for every contrast pair.

    Args:
        predictions (np.ndarray): Predicted maps, shape ``(n, ...)``.
        targets (np.ndarray): Target maps, shape ``(n, ...)``.
        brain_mask (np.ndarray): Shared brain mask.

    Returns:
        np.ndarray: Similarity matrix of shape ``(n, n)``.
    """
    pred = flatten_masked_volumes(predictions, brain_mask)
    tgt = flatten_masked_volumes(targets, brain_mask)
    pred = pred - pred.mean(axis=1, keepdims=True)
    tgt = tgt - tgt.mean(axis=1, keepdims=True)
    pred_norm = np.linalg.norm(pred, axis=1)
    tgt_norm = np.linalg.norm(tgt, axis=1)
    denominator = pred_norm[:, None] * tgt_norm[None, :]
    numerator = pred @ tgt.T
    similarities = np.zeros_like(numerator)
    valid = np.isfinite(denominator) & (denominator > 1e-8)
    similarities[valid] = numerator[valid] / denominator[valid]
    return similarities


def pairwise_matching_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
    brain_mask: np.ndarray,
) -> float | None:
    """Fraction of contrasts whose true map is closer than each other map.

    This is the Mitchell-style identification score: for query ``i``, how often
    ``corr(pred_i, target_i)`` exceeds ``corr(pred_i, target_j)``.

    Args:
        predictions (np.ndarray): Predicted maps, shape ``(n, ...)``.
        targets (np.ndarray): Target maps, same leading size as ``predictions``.
        brain_mask (np.ndarray): Shared brain mask.

    Returns:
        float | None: Mean accuracy, or ``None`` when fewer than two maps are scored.
    """
    if len(predictions) < 2:
        return None
    similarities = correlation_matrix(predictions, targets, brain_mask)
    accuracies = []
    for row_index in range(similarities.shape[0]):
        diagonal = similarities[row_index, row_index]
        if not np.isfinite(diagonal):
            continue
        others = np.delete(similarities[row_index], row_index)
        others = others[np.isfinite(others)]
        if others.size == 0:
            continue
        accuracies.append(float(np.mean(diagonal > others)))
    if not accuracies:
        return None
    return float(np.mean(accuracies))
