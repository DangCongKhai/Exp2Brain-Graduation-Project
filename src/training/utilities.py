"""Load experiment metrics, plot curves, and score per-sample correlations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from pydantic import BaseModel
from torch.utils.data import DataLoader

from src.training.config import TrainConfig, experiment_run_dir, load_train_config
from src.training.metrics import pearson_correlations


class SplitCorrelationSummary(BaseModel):
    experiment_name: str
    split: str
    n_samples: int
    mean: float
    median: float


def _lightning_version_index(metrics_path: Path) -> int:
    name = metrics_path.parent.name
    if name.startswith("version_"):
        try:
            return int(name.split("_", 1)[1])
        except ValueError:
            return -1
    return -1


def find_latest_metrics_csv(run_dir: Path | str) -> Path | None:
    logs_dir = Path(run_dir) / "logs"
    if not logs_dir.is_dir():
        return None
    candidates: list[Path] = []
    for version_dir in logs_dir.iterdir():
        metrics_path = version_dir / "metrics.csv"
        if version_dir.is_dir() and metrics_path.exists():
            candidates.append(metrics_path)
    if not candidates:
        return None
    return sorted(candidates, key=_lightning_version_index)[-1]


def find_best_corr_checkpoint(run_dir: Path | str) -> Path | None:
    checkpoints_dir = Path(run_dir) / "checkpoints"
    if not checkpoints_dir.exists():
        checkpoints_dir = Path(run_dir)
    matches = sorted(checkpoints_dir.glob("best-corr*.ckpt"))
    if not matches:
        return None
    return matches[-1]


def load_experiment_metrics(metrics_path: Path | str) -> pd.DataFrame:
    return pd.read_csv(metrics_path)


def plot_learning_curves(
    metrics: pd.DataFrame,
    *,
    title: str | None = None,
    output_path: Path | str | None = None,
) -> Figure:
    """Plot train/val MSE and Pearson curves from a Lightning metrics CSV."""
    train_metrics = (
        metrics.dropna(subset=["train/mse"]).sort_values("epoch")
        if "train/mse" in metrics.columns
        else metrics.iloc[0:0]
    )
    validation_metrics = (
        metrics.dropna(subset=["val/mse"]).sort_values("epoch")
        if "val/mse" in metrics.columns
        else metrics.iloc[0:0]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if not train_metrics.empty:
        axes[0].plot(train_metrics["epoch"], train_metrics["train/mse"], label="train")
    if not validation_metrics.empty:
        axes[0].plot(
            validation_metrics["epoch"], validation_metrics["val/mse"], label="validation"
        )
        best_mse_row = validation_metrics.loc[validation_metrics["val/mse"].idxmin()]
        axes[0].axvline(
            best_mse_row["epoch"],
            color="0.35",
            linestyle="--",
            linewidth=1,
            label=f"best val MSE (epoch {int(best_mse_row['epoch'])})",
        )
        mse_values = [float(validation_metrics["val/mse"].max())]
        if not train_metrics.empty and (train_metrics["epoch"] > 0).any():
            mse_values.append(
                float(train_metrics.loc[train_metrics["epoch"] > 0, "train/mse"].max())
            )
        axes[0].set_ylim(0, max(mse_values) * 1.35)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].set_title("Mean squared error")
    axes[0].legend(fontsize=8)

    if "train/corr" in metrics.columns:
        train_corr = metrics.dropna(subset=["train/corr"]).sort_values("epoch")
        if not train_corr.empty:
            axes[1].plot(train_corr["epoch"], train_corr["train/corr"], label="train")
    if "val/corr" in metrics.columns:
        validation_corr = metrics.dropna(subset=["val/corr"]).sort_values("epoch")
        if not validation_corr.empty:
            axes[1].plot(
                validation_corr["epoch"],
                validation_corr["val/corr"],
                label="validation",
            )
            best_corr_row = validation_corr.loc[validation_corr["val/corr"].idxmax()]
            axes[1].axvline(
                best_corr_row["epoch"],
                color="0.35",
                linestyle="--",
                linewidth=1,
                label=f"best val correlation (epoch {int(best_corr_row['epoch'])})",
            )
    axes[1].axhline(0, color="0.7", linewidth=0.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pearson r")
    axes[1].set_title("Correlation")
    axes[1].legend(fontsize=8)

    if title:
        fig.suptitle(title)
        fig.tight_layout()
    else:
        fig.tight_layout()
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
    return fig


def plot_correlation_distribution(
    correlations: np.ndarray,
    *,
    title: str | None = None,
    output_path: Path | str | None = None,
) -> Figure:
    """Histogram of per-sample Pearson r with mean and median marked."""
    values = np.asarray(correlations, dtype=np.float64).reshape(-1)
    mean_value = float(np.mean(values)) if values.size else float("nan")
    median_value = float(np.median(values)) if values.size else float("nan")
    fig, axis = plt.subplots(figsize=(7.5, 4))
    if values.size:
        axis.hist(values, bins=min(40, max(values.size, 1)), color="C0", alpha=0.75)
        axis.axvline(
            mean_value,
            color="C3",
            linestyle="--",
            label=f"mean {mean_value:.3f}",
        )
        axis.axvline(
            median_value,
            color="C1",
            linestyle="-",
            label=f"median {median_value:.3f}",
        )
    axis.axvline(0, color="0.7", linewidth=0.8)
    axis.set_xlabel("Pearson r")
    axis.set_ylabel("Count")
    axis.set_title(title or "Correlation distribution")
    axis.legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
    return fig


def summarize_correlations(
    correlations: np.ndarray, *, experiment_name: str, split: str
) -> SplitCorrelationSummary:
    values = np.asarray(correlations, dtype=np.float64).reshape(-1)
    return SplitCorrelationSummary(
        experiment_name=experiment_name,
        split=split,
        n_samples=int(values.size),
        mean=float(np.mean(values)) if values.size else float("nan"),
        median=float(np.median(values)) if values.size else float("nan"),
    )


def load_trained_module(
    checkpoint_path: Path | str,
    run_dir: Path | str,
    repo_root: Path | str,
):
    """Rebuild a run from ``train_config.json`` and a checkpoint state dict.

    Args:
        checkpoint_path (Path | str): Lightning ``.ckpt`` file.
        run_dir (Path | str): Experiment run directory with ``train_config.json``.
        repo_root (Path | str): Repository root used to resolve the brain mask.

    Returns:
        Text2BrainLightningModule: Model ready for eval.
    """
    from src.training.lightning_module import Text2BrainLightningModule

    config = load_train_config(Path(run_dir) / "train_config.json")
    module = Text2BrainLightningModule(config, repo_root)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    module.load_state_dict(checkpoint["state_dict"])
    return module


def eval_dataloader_for_split(datamodule, split: str) -> DataLoader:
    rows_by_split = {
        "train": datamodule.train_rows,
        "val": datamodule.val_rows,
        "test": datamodule.test_rows,
    }
    if split not in rows_by_split:
        raise ValueError(f"Unknown split: {split}")
    return datamodule._dataloader(rows_by_split[split], shuffle=False)


@torch.no_grad()
def score_split_correlations(
    module,
    dataloader: DataLoader,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run the model on a split and return one Pearson r per sample.

    Args:
        module: Lightning module with ``brain_mask`` and a ``model``.
        dataloader (DataLoader): Batches with ``input_ids``, ``attention_mask``,
            and ``target``.
        device (torch.device | None): Device for inference. Defaults to the
            module device.

    Returns:
        np.ndarray: Per-sample correlations.
    """
    module.eval()
    target_device = device or next(module.parameters()).device
    module.to(target_device)
    correlations: list[np.ndarray] = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(target_device)
        attention_mask = batch["attention_mask"].to(target_device)
        target = batch["target"].to(target_device)
        prediction = module.model(input_ids, attention_mask)
        batch_correlations = pearson_correlations(
            prediction, target, module.brain_mask
        )
        correlations.append(batch_correlations.detach().cpu().numpy())
    if not correlations:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(correlations, axis=0)


def load_run_config(run_dir: Path | str) -> TrainConfig:
    return load_train_config(Path(run_dir) / "train_config.json")


def resolve_experiment_run_dir(
    repo_root: Path | str,
    experiment_name: str,
    *,
    checkpoint_dir: str = "outputs/text2brain",
    seed: int = 42,
) -> Path:
    return experiment_run_dir(repo_root, checkpoint_dir, experiment_name, seed)
