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
    min: float
    max: float


class SplitPredictionRange(BaseModel):
    experiment_name: str
    split: str
    n_samples: int
    min: float
    max: float
    mean: float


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
        min=float(np.min(values)) if values.size else float("nan"),
        max=float(np.max(values)) if values.size else float("nan"),
    )


def _masked_prediction_voxels(
    prediction: torch.Tensor, brain_mask: torch.Tensor | None
) -> torch.Tensor:
    flat = prediction.reshape(prediction.shape[0], -1)
    if brain_mask is None:
        return flat
    keep = brain_mask.reshape(-1) > 0
    return flat[:, keep]


def _pivot_split_table(
    rows: list[dict],
    field_columns: list[tuple[str, str]],
) -> pd.DataFrame:
    preferred_splits = ["train", "test"]
    experiment_order: list[str] = []
    by_experiment: dict[str, dict[str, dict]] = {}
    extra_splits: list[str] = []
    for row in rows:
        experiment_name = row["experiment_name"]
        split = row["split"]
        if experiment_name not in by_experiment:
            experiment_order.append(experiment_name)
            by_experiment[experiment_name] = {}
        by_experiment[experiment_name][split] = row
        if split not in preferred_splits and split not in extra_splits:
            extra_splits.append(split)
    splits = preferred_splits + extra_splits
    if not rows:
        columns = ["experiment_name"]
        for split in preferred_splits:
            for _, column_suffix in field_columns:
                columns.append(f"{split}_{column_suffix}")
        return pd.DataFrame(columns=columns)
    records: list[dict] = []
    for experiment_name in experiment_order:
        record: dict[str, object] = {"experiment_name": experiment_name}
        for split in splits:
            payload = by_experiment[experiment_name].get(split)
            for source_field, column_suffix in field_columns:
                record[f"{split}_{column_suffix}"] = (
                    payload[source_field] if payload is not None else None
                )
        records.append(record)
    return pd.DataFrame.from_records(records)


def write_experiment_summary_tables(
    correlation_rows: list[SplitCorrelationSummary],
    prediction_rows: list[SplitPredictionRange],
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Write wide train/test correlation and prediction-range CSVs.

    Args:
        correlation_rows (list[SplitCorrelationSummary]): Per-split Pearson stats.
        prediction_rows (list[SplitPredictionRange]): Per-split prediction ranges.
        output_dir (Path | str): Directory for the two CSV files.

    Returns:
        tuple[Path, Path]: Paths to ``correlation_summary.csv`` and
        ``prediction_range.csv``.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    correlation_path = output / "correlation_summary.csv"
    prediction_path = output / "prediction_range.csv"
    _pivot_split_table(
        [row.model_dump() for row in correlation_rows],
        [
            ("n_samples", "n"),
            ("mean", "mean"),
            ("median", "median"),
            ("min", "min"),
            ("max", "max"),
        ],
    ).to_csv(correlation_path, index=False)
    _pivot_split_table(
        [row.model_dump() for row in prediction_rows],
        [("min", "min"), ("max", "max"), ("mean", "mean")],
    ).to_csv(prediction_path, index=False)
    return correlation_path, prediction_path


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
def score_split(
    module,
    dataloader: DataLoader,
    *,
    experiment_name: str,
    split: str,
    device: torch.device | None = None,
) -> tuple[np.ndarray, SplitPredictionRange]:
    """Run the model on a split; return Pearson r and prediction range.

    Args:
        module: Lightning module with ``brain_mask`` and a ``model``.
        dataloader (DataLoader): Batches with ``input_ids``, ``attention_mask``,
            and ``target``.
        experiment_name (str): Experiment name stored on the range row.
        split (str): Split name stored on the range row.
        device (torch.device | None): Device for inference. Defaults to the
            module device.

    Returns:
        tuple[np.ndarray, SplitPredictionRange]: Per-sample correlations and
        brain-masked prediction min/max/mean.
    """
    module.eval()
    target_device = device or next(module.parameters()).device
    module.to(target_device)
    correlations: list[np.ndarray] = []
    prediction_min = float("inf")
    prediction_max = float("-inf")
    prediction_sum = 0.0
    prediction_count = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(target_device)
        attention_mask = batch["attention_mask"].to(target_device)
        target = batch["target"].to(target_device)
        prediction = module.model(input_ids, attention_mask)
        batch_correlations = pearson_correlations(
            prediction, target, module.brain_mask
        )
        correlations.append(batch_correlations.detach().cpu().numpy())
        voxels = _masked_prediction_voxels(prediction, module.brain_mask)
        if voxels.numel() == 0:
            continue
        prediction_min = min(prediction_min, float(voxels.min().item()))
        prediction_max = max(prediction_max, float(voxels.max().item()))
        prediction_sum += float(voxels.sum().item())
        prediction_count += int(voxels.numel())
    if correlations:
        correlation_values = np.concatenate(correlations, axis=0)
    else:
        correlation_values = np.zeros((0,), dtype=np.float32)
    if prediction_count == 0:
        prediction_min = float("nan")
        prediction_max = float("nan")
        prediction_mean = float("nan")
    else:
        prediction_mean = prediction_sum / prediction_count
    prediction_range = SplitPredictionRange(
        experiment_name=experiment_name,
        split=split,
        n_samples=int(correlation_values.size),
        min=prediction_min,
        max=prediction_max,
        mean=prediction_mean,
    )
    return correlation_values, prediction_range


def score_split_correlations(
    module,
    dataloader: DataLoader,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    correlations, _ = score_split(
        module,
        dataloader,
        experiment_name="",
        split="",
        device=device,
    )
    return correlations


@torch.no_grad()
def predict_text_samples(
    module,
    rows: list[dict],
    tokenizer,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    """Predict cropped maps from ``{\"text\": ...}`` rows.

    Args:
        module: Lightning module with a ``model``.
        rows (list[dict]): Sample dicts that each contain ``text``.
        tokenizer: SciBERT tokenizer used at train time.
        device (torch.device | None): Device for inference.

    Returns:
        np.ndarray: Predicted maps, shape ``(n, 40, 48, 40)``.
    """
    from torch.nn.utils.rnn import pad_sequence

    from src.training.datamodule import tokenize_experiment_rows

    tokenized_rows = [dict(row) for row in rows]
    tokenize_experiment_rows(tokenized_rows, tokenizer)
    module.eval()
    target_device = device or next(module.parameters()).device
    module.to(target_device)
    input_ids = [
        torch.tensor(row["input_ids"], dtype=torch.long) for row in tokenized_rows
    ]
    attention_masks = [torch.ones_like(ids) for ids in input_ids]
    batched_ids = pad_sequence(input_ids, batch_first=True).to(target_device)
    batched_masks = pad_sequence(attention_masks, batch_first=True).to(target_device)
    prediction = module.model(batched_ids, batched_masks)
    volumes = prediction.detach().cpu().numpy()
    if volumes.ndim == 5 and volumes.shape[1] == 1:
        volumes = volumes[:, 0]
    return volumes


def plot_predicted_maps(
    volumes: np.ndarray,
    titles: list[str],
    *,
    output_path: Path | str | None = None,
    max_title_length: int = 60,
) -> list:
    """Plot each predicted map as a nilearn glass brain and ortho stat map.

    Color limits are shared across the batch. ``vmax`` is the batch maximum so
    low-amplitude predictions stay visible; threshold is 0.15 of that max,
    matching the sandbox 0.15 cutoff on a 0-1 scale.
    """
    import nibabel as nib
    from nilearn import plotting

    from src.maps.activation_volume import cropped_mni_affine

    maps = np.asarray(volumes)
    if maps.ndim == 3:
        maps = maps[np.newaxis, ...]
    n_samples = maps.shape[0]
    map_min = float(np.min(maps)) if maps.size else 0.0
    vmax = float(np.max(maps)) if maps.size else 1.0
    vmin = 0.0 if map_min >= 0.0 else map_min
    threshold = 0.15 * vmax if vmax > 0 else 0.0
    affine = cropped_mni_affine()
    images = [
        nib.Nifti1Image(maps[sample_index].astype(np.float32), affine)
        for sample_index in range(n_samples)
    ]
    cut_coords = None
    if images:
        cut_coords = plotting.find_xyz_cut_coords(images[0])
    displays = []
    for sample_index, image in enumerate(images):
        title = (
            titles[sample_index]
            if sample_index < len(titles)
            else f"sample {sample_index}"
        )
        if len(title) > max_title_length:
            title = title[: max_title_length - 1] + "…"
        glass_display = plotting.plot_glass_brain(
            image,
            display_mode="lyrz",
            colorbar=True,
            cmap="hot",
            vmin=vmin,
            vmax=vmax,
            threshold=threshold,
            plot_abs=False,
            title=title,
            figure=plt.figure(figsize=(14, 3.4)),
        )
        displays.append(glass_display)
        try:
            ortho_display = plotting.plot_stat_map(
                image,
                display_mode="ortho",
                cut_coords=cut_coords,
                colorbar=True,
                cmap="hot",
                vmin=vmin,
                vmax=vmax,
                threshold=threshold,
                title=title,
                figure=plt.figure(figsize=(10, 3.2)),
            )
            displays.append(ortho_display)
        except Exception as error:
            print(f"Orthogonal view skipped for {title}: {error}")
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        for display_index, display in enumerate(displays):
            display.savefig(
                output.with_name(f"{output.stem}_{display_index}{output.suffix}"),
                dpi=150,
            )
    return displays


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
