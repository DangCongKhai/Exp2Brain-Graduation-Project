"""Lightning wrapper around Text2Brain with a swappable loss name."""

from __future__ import annotations

import torch
import torch.nn as nn
from lightning.pytorch import LightningModule
from transformers import get_linear_schedule_with_warmup

from src.models.text2brain_model import Text2BrainModel
from src.training.config import TrainConfig
from src.training.metrics import mean_pearson_correlation


def build_loss(loss_name: str) -> nn.Module:
    if loss_name == "mse":
        return nn.MSELoss(reduction="mean")
    raise ValueError(f"Unsupported loss_name: {loss_name}")


class Text2BrainLightningModule(LightningModule):
    def __init__(self, config: TrainConfig) -> None:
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
        )
        self.loss_fn = build_loss(config.loss_name)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.model(input_ids, attention_mask)

    def _step(self, batch: dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        prediction = self.model(batch["input_ids"], batch["attention_mask"])
        target = batch["target"]
        loss = self.loss_fn(prediction, target)
        self.log(f"{stage}/mse", loss, prog_bar=True, on_step=False, on_epoch=True)
        if stage != "train":
            correlation = mean_pearson_correlation(prediction, target)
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
        optimizer = torch.optim.AdamW(
            [
                {"params": self.model.fc.parameters(), "lr": self.config.decoder_learning_rate},
                {
                    "params": self.model.decoder.parameters(),
                    "lr": self.config.decoder_learning_rate,
                },
                {
                    "params": self.model.encoder.parameters(),
                    "lr": self.config.encoder_learning_rate,
                },
            ],
            weight_decay=self.config.weight_decay,
        )
        total_steps = int(self.trainer.estimated_stepping_batches)
        warmup_steps = max(total_steps // 3, 0)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(total_steps, 1),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
