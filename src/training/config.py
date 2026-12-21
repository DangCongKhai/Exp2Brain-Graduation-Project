"""Hyperparameters for text-to-brain training."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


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
    freeze_encoder: bool = False
    encoder_pooling: Literal["pooler", "mean"] = "pooler"
    unfreeze_encoder_last_n_layers: int | None = Field(default=None, ge=0)
    loss_name: str = "mse"
    peak_weight: float = 10.0
    corr_weight: float = Field(default=0.01, ge=0.0)
    use_text_variants: bool = False
    text_variant_checks: list[str] = Field(default_factory=lambda: ["ok"])
    dataset: str = ""
    output_activation: Literal["none", "sigmoid", "relu"] = "none"
    output_batchnorm: bool = True
    experiment_name: str = "default"
    epochs: int = 1000
    early_stopping_patience: int = 200
    disable_early_stopping: bool = False
    lr_schedule: Literal["linear_warmup", "constant"] = "linear_warmup"
    train_subset_size: int | None = Field(default=None, ge=1)
    weight_decay: float = 1e-6
    num_workers: int = 4
    checkpoint_dir: str = "outputs/text2brain"
    input_text_mode: Literal["original", "title-only"] = Field(
        default="original", description="Text used for the training split only."
    )
    shuffle_train_text: bool = False
    whole_word_mask_probability: float = Field(default=0.0, ge=0.0, lt=1.0)
    experiment_blocks_path: str = "data/processed/experiment_blocks.jsonl"
    activation_index_path: str = "data/processed/activation_maps/index.jsonl"
    activation_maps_root: str = "data/processed/activation_maps"
    brain_mask_path: str = "data/processed/activation_maps/brain_mask.npy"

    @field_validator("text_variant_checks")
    @classmethod
    def reject_meaning_changing_checks(cls, checks: list[str]) -> list[str]:
        """Keep paraphrases that reverse or invent the contrast out of training.

        Args:
            checks (list[str]): Check tags the training step may sample.

        Returns:
            list[str]: The same tags when none of them change the claimed relation.
        """
        blocked = sorted(set(checks) & MEANING_CHANGING_TEXT_VARIANT_CHECKS)
        if blocked:
            raise ValueError(
                "text_variant_checks cannot include meaning-changing tags: "
                + ", ".join(blocked)
            )
        return checks

    @model_validator(mode="after")
    def derive_paths_from_dataset(self) -> TrainConfig:
        """Fill data paths from ``dataset`` unless a custom path was set.

        Returns:
            TrainConfig: Config whose default processed paths point at the dataset.
        """
        if not self.dataset:
            return self
        for field_name, suffix in _DATASET_PATH_SUFFIXES.items():
            current = getattr(self, field_name)
            legacy = f"data/processed/{suffix}"
            derived = f"data/{self.dataset}/processed/{suffix}"
            if current in {legacy, derived}:
                object.__setattr__(self, field_name, derived)
        return self


MEANING_CHANGING_TEXT_VARIANT_CHECKS = frozenset(
    {
        "direction_flipped",
        "vs_gained_direction",
        "association_sign",
        "main_effect",
        "association",
        "connectivity",
        "seed",
    }
)
_DATASET_PATH_SUFFIXES = {
    "experiment_blocks_path": "experiment_blocks.jsonl",
    "activation_index_path": "activation_maps/index.jsonl",
    "activation_maps_root": "activation_maps",
    "brain_mask_path": "activation_maps/brain_mask.npy",
}


def load_train_config(path: Path | str) -> TrainConfig:
    config_path = Path(path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return TrainConfig.model_validate(payload)


def resolve_repo_path(repo_root: Path | str, path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path(repo_root) / path


def experiment_run_dir(
    repo_root: Path | str,
    checkpoint_dir: str | Path,
    experiment_name: str,
    seed: int,
) -> Path:
    return resolve_repo_path(repo_root, checkpoint_dir) / experiment_name / f"seed{seed}"


def merge_train_config(
    base: TrainConfig, overlay: dict[str, Any], experiment_name: str
) -> TrainConfig:
    payload = base.model_dump()
    new_dataset = overlay.get("dataset")
    if new_dataset and new_dataset != base.dataset:
        for field_name, suffix in _DATASET_PATH_SUFFIXES.items():
            derived_from_base = f"data/{base.dataset}/processed/{suffix}"
            if field_name not in overlay and payload.get(field_name) == derived_from_base:
                payload.pop(field_name)
    payload.update(overlay)
    payload["experiment_name"] = experiment_name
    return TrainConfig.model_validate(payload)


_LAST_EPOCH_FILENAME = re.compile(r"last-epoch=(\d+)")


def last_epoch_checkpoint_epoch(path: Path | str) -> int:
    """Read the epoch number from a ``last-epoch=NNN.ckpt`` filename.

    Args:
        path (Path | str): Checkpoint path.

    Returns:
        int: Epoch in the filename, or ``-1`` when the name does not match.
    """
    match = _LAST_EPOCH_FILENAME.search(Path(path).name)
    if match is None:
        return -1
    return int(match.group(1))


def find_latest_epoch_checkpoint(directory: Path | str) -> Path | None:
    """Return the ``last-epoch`` checkpoint with the highest epoch number.

    Args:
        directory (Path | str): Directory that may contain ``last-epoch=*.ckpt``.

    Returns:
        Path | None: The newest final-epoch checkpoint, or ``None``.
    """
    matches = [path for path in Path(directory).glob("last-epoch*.ckpt") if path.is_file()]
    if not matches:
        return None
    return max(matches, key=last_epoch_checkpoint_epoch)


def resolve_resume_checkpoint(
    checkpoint_dir: Path | str,
    ckpt_path: Path | str | None = None,
    *,
    repo_root: Path | str | None = None,
    no_resume: bool = False,
) -> Path | None:
    """Pick a Lightning checkpoint to resume from.

    An explicit ``ckpt_path`` wins. Otherwise the highest ``last-epoch=*.ckpt``
    in ``checkpoint_dir`` is used when one exists.

    Args:
        checkpoint_dir (Path | str): Directory that holds ``last-epoch=*.ckpt``.
        ckpt_path (Path | str | None): Optional override, relative to ``repo_root``.
        repo_root (Path | str | None): Used to resolve a relative ``ckpt_path``.
        no_resume (bool): If True, ignore ``last-epoch`` files unless ``ckpt_path`` is set.

    Returns:
        Path | None: Checkpoint to pass to ``Trainer.fit``, or ``None`` to start fresh.
    """
    if ckpt_path is not None:
        path = Path(ckpt_path)
        if not path.is_absolute() and repo_root is not None:
            return Path(repo_root) / path
        return path
    if no_resume:
        return None
    return find_latest_epoch_checkpoint(checkpoint_dir)

