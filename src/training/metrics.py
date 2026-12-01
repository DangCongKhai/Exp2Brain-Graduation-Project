"""Validation metrics for text-to-brain maps."""

from __future__ import annotations

import torch


def pearson_correlations_with_validity(
    prediction: torch.Tensor,
    target: torch.Tensor,
    brain_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each sample's Pearson r and whether that correlation is defined.

    Args:
        prediction (torch.Tensor): Predicted maps, shape ``(batch, ...)``.
        target (torch.Tensor): Target maps, same shape as ``prediction``.
        brain_mask (torch.Tensor | None): Optional brain voxel mask.

    Returns:
        tuple: Scores (zero for undefined correlations) and their validity mask.
    """
    pred = prediction.reshape(prediction.shape[0], -1)
    tgt = target.reshape(target.shape[0], -1)
    if brain_mask is not None:
        keep = brain_mask.reshape(-1) > 0
        pred = pred[:, keep]
        tgt = tgt[:, keep]
    pred = pred - pred.mean(dim=1, keepdim=True)
    tgt = tgt - tgt.mean(dim=1, keepdim=True)
    numerator = (pred * tgt).sum(dim=1)
    denominator = pred.norm(dim=1) * tgt.norm(dim=1)
    valid = (denominator > 1e-8) & torch.isfinite(denominator) & torch.isfinite(numerator)
    correlations = torch.zeros_like(numerator)
    correlations[valid] = numerator[valid] / denominator[valid]
    return correlations, valid


def pearson_correlations(
    prediction: torch.Tensor,
    target: torch.Tensor,
    brain_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return pearson_correlations_with_validity(prediction, target, brain_mask)[0]


def mean_pearson_correlation(
    prediction: torch.Tensor,
    target: torch.Tensor,
    brain_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return pearson_correlations(prediction, target, brain_mask).mean()
