"""Hyperparameters for text-to-brain training."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class TrainConfig(BaseModel):
    seed: int = 42
    batch_size: int = 16
    encoder_learning_rate: float = 1e-5
    decoder_learning_rate: float = 3e-2
    dropout: float = 0.5
    fc_channels: int = 64
    decoder_filters: int = 32
    decoder_input_shape: list[int] = Field(default_factory=lambda: [4, 5, 4])
    pretrained_bert_dir: str = "allenai/scibert_scivocab_uncased"
    loss_name: str = "mse"
    epochs: int = 200
    early_stopping_patience: int = 20
    weight_decay: float = 1e-6
    num_workers: int = 4
    checkpoint_dir: str = "outputs/text2brain"
    experiment_blocks_path: str = "data/processed/experiment_blocks.jsonl"
    activation_index_path: str = "data/processed/activation_maps/index.jsonl"
    activation_maps_root: str = "data/processed/activation_maps"


def load_train_config(path: Path | str) -> TrainConfig:
    config_path = Path(path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return TrainConfig.model_validate(payload)


def resolve_repo_path(repo_root: Path | str, path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path(repo_root) / path
