"""Lightning wrapper around Text2Brain with a swappable loss name."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from transformers import get_linear_schedule_with_warmup

from src.maps.activation_volume import CROP_SHAPE
from src.models.text2brain_model import Text2BrainModel
from src.training.config import TrainConfig, resolve_repo_path
from src.training.metrics import (
    differentiable_mean_pearson_correlation,
    mean_pearson_correlation,
)


class PeakWeightedMSELoss(nn.Module):
    def __init__(self, peak_weight: float) -> None:
        super().__init__()
        self.peak_weight = peak_weight

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weight = 1.0 + self.peak_weight * target
        return (weight * (prediction - target) ** 2).mean()


class BrainMaskedMSELoss(nn.Module):
    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        brain_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred, tgt = masked_voxels(prediction, target, brain_mask)
        return F.mse_loss(pred, tgt)


class PeakWeightedMSECorrLoss(nn.Module):
    def __init__(self, peak_weight: float, corr_weight: float) -> None:
        super().__init__()
        self.peak_weight = peak_weight
        self.corr_weight = corr_weight

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        brain_mask: torch.Tensor,
    ) -> torch.Tensor:
        weight = 1.0 + self.peak_weight * target
        peak_term = (weight * (prediction - target) ** 2).mean()
        correlation = differentiable_mean_pearson_correlation(
            prediction, target, brain_mask
        )
        return peak_term + self.corr_weight * (1.0 - correlation)


class BrainMaskedPeakWeightedMSECorrLoss(nn.Module):
    def __init__(self, peak_weight: float, corr_weight: float) -> None:
        super().__init__()
        self.peak_weight = peak_weight
        self.corr_weight = corr_weight

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        brain_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred, tgt = masked_voxels(prediction, target, brain_mask)
        weight = 1.0 + self.peak_weight * tgt
        peak_term = (weight * (pred - tgt) ** 2).mean()
        correlation = differentiable_mean_pearson_correlation(
            prediction, target, brain_mask
        )
        return peak_term + self.corr_weight * (1.0 - correlation)


class BrainMaskedPeakWeightedMSELoss(nn.Module):
    def __init__(self, peak_weight: float) -> None:
        super().__init__()
        self.peak_weight = peak_weight

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        brain_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred, tgt = masked_voxels(prediction, target, brain_mask)
        weight = 1.0 + self.peak_weight * tgt
        return (weight * (pred - tgt) ** 2).mean()


def masked_voxels(
    prediction: torch.Tensor, target: torch.Tensor, brain_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = brain_mask.reshape(-1) > 0
    pred = prediction.reshape(prediction.shape[0], -1)[:, keep]
    tgt = target.reshape(target.shape[0], -1)[:, keep]
    return pred, tgt


def learning_rate_schedule(optimizer, lr_schedule: str, total_steps: int):
    """Return AdamW alone, or AdamW with linear warmup.

    ``constant`` leaves the learning rates in the optimizer unchanged for
    every step. ``linear_warmup`` warms up for one third of ``total_steps``
    and then decays to zero.

    Args:
        optimizer: Optimizer whose learning rates are already set.
        lr_schedule (str): ``constant`` or ``linear_warmup``.
        total_steps (int): Optimizer steps across the whole fit.

    Returns:
        Optimizer or a Lightning optimizer-config dict.
    """
    if lr_schedule == "constant":
        return optimizer
    if lr_schedule != "linear_warmup":
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule}")
    warmup_steps = max(int(total_steps) // 3, 0)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(int(total_steps), 1),
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "step",
        },
    }


def build_loss(
    loss_name: str, peak_weight: float = 10.0, corr_weight: float = 0.01
) -> nn.Module:
    if loss_name == "mse":
        return nn.MSELoss(reduction="mean")
    if loss_name == "peak_weighted_mse":
        return PeakWeightedMSELoss(peak_weight)
    if loss_name == "peak_weighted_mse_corr":
        return PeakWeightedMSECorrLoss(peak_weight, corr_weight)
    if loss_name == "brain_masked_mse":
        return BrainMaskedMSELoss()
    if loss_name == "brain_masked_peak_weighted_mse":
        return BrainMaskedPeakWeightedMSELoss(peak_weight)
    if loss_name == "brain_masked_peak_weighted_mse_corr":
        return BrainMaskedPeakWeightedMSECorrLoss(peak_weight, corr_weight)
    raise ValueError(f"Unsupported loss_name: {loss_name}")


def load_cropped_brain_mask(
    brain_mask_path: Path | str,
    repo_root: Path | str | None = None,
) -> torch.Tensor:
    if repo_root is not None:
        mask_path = resolve_repo_path(repo_root, brain_mask_path)
    else:
        mask_path = Path(brain_mask_path)
    if not mask_path.exists():
        raise FileNotFoundError(
            f"Brain mask not found at {mask_path}. "
            "Rebuild activation maps first (python scripts/build_activation_maps.py)."
        )
    mask = np.load(mask_path)
    if tuple(mask.shape) != CROP_SHAPE:
        raise ValueError(
            f"Brain mask shape {mask.shape} does not match cropped map {CROP_SHAPE}"
        )
    return torch.from_numpy(np.ascontiguousarray(mask)).bool()


class Text2BrainLightningModule(LightningModule):
    def __init__(
        self, config: TrainConfig, repo_root: Path | str | None = None
    ) -> None:
        super().__init__()
        self.config = config
        self.save_hyperparameters(config.model_dump())
        self.model = Text2BrainModel(
            out_channels=1,
            fc_channels=config.fc_channels,
            decoder_filters=config.decoder_filters,
            pretrained_bert_dir=config.pretrained_bert_dir,
            drop_p=config.dropout,
            decoder_input_shape=config.decoder_input_shape,
            output_activation=config.output_activation,
            output_batchnorm=config.output_batchnorm,
            freeze_encoder=config.freeze_encoder,
            encoder_pooling=config.encoder_pooling,
            unfreeze_encoder_last_n_layers=config.unfreeze_encoder_last_n_layers,
        )
        self.loss_fn = build_loss(
            config.loss_name, config.peak_weight, config.corr_weight
        )
        self.register_buffer(
            "brain_mask",
            load_cropped_brain_mask(config.brain_mask_path, repo_root),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.model(input_ids, attention_mask)

    def _step(self, batch: dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        prediction = self.model(batch["input_ids"], batch["attention_mask"])
        target = batch["target"]
        if isinstance(
            self.loss_fn,
            (
                BrainMaskedMSELoss,
                BrainMaskedPeakWeightedMSELoss,
                BrainMaskedPeakWeightedMSECorrLoss,
                PeakWeightedMSECorrLoss,
            ),
        ):
            loss = self.loss_fn(prediction, target, self.brain_mask)
        else:
            loss = self.loss_fn(prediction, target)
        unweighted_mse = F.mse_loss(prediction, target)
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(
            f"{stage}/mse", unweighted_mse, prog_bar=True, on_step=False, on_epoch=True
        )
        correlation = mean_pearson_correlation(
            prediction, target, self.brain_mask
        )
        self.log(
            f"{stage}/corr",
            correlation,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )
        return loss

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._step(batch, "val")

    def test_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._step(batch, "test")

    def configure_optimizers(self):
        parameter_groups = [
            {"params": self.model.fc.parameters(), "lr": self.config.decoder_learning_rate},
            {
                "params": self.model.decoder.parameters(),
                "lr": self.config.decoder_learning_rate,
            },
        ]
        trainable_encoder_parameters = [
            parameter
            for parameter in self.model.encoder.parameters()
            if parameter.requires_grad
        ]
        if trainable_encoder_parameters:
            parameter_groups.append(
                {
                    "params": trainable_encoder_parameters,
                    "lr": self.config.encoder_learning_rate,
                }
            )
        optimizer = torch.optim.AdamW(
            parameter_groups,
            weight_decay=self.config.weight_decay,
        )
        return learning_rate_schedule(
            optimizer,
            self.config.lr_schedule,
            total_steps=int(self.trainer.estimated_stepping_batches),
        )
