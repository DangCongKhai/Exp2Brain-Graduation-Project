"""Load experiment metrics, plot curves, and score per-sample correlations."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from pydantic import BaseModel
from torch.utils.data import DataLoader

from src.training.config import (
    TrainConfig,
    experiment_run_dir,
    find_latest_epoch_checkpoint,
    load_train_config,
)
from src.training.metrics import pearson_correlations_with_validity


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
    run = Path(run_dir)
    matches = [path for path in (run / "checkpoints").glob("best-corr*.ckpt") if path.is_file()]
    if not matches:
        matches = [path for path in run.glob("best-corr*.ckpt") if path.is_file()]
    if len(matches) <= 1:
        return matches[0] if matches else None

    recorded_scores: dict[int, float] = {}
    metrics_path = find_latest_metrics_csv(run)
    if metrics_path is not None:
        metrics = load_experiment_metrics(metrics_path)
        if {"epoch", "val/corr"} <= set(metrics.columns):
            for epoch, scores in metrics.groupby("epoch")["val/corr"]:
                scores = pd.to_numeric(scores, errors="coerce")
                finite = scores[np.isfinite(scores)].unique()
                if len(finite) == 1:
                    recorded_scores[int(epoch)] = float(finite[0])

    candidates = {}
    exact = {}
    for path in matches:
        label = re.search(r"epoch=(\d+).*?val_corr=(-?\d+(?:\.\d+)?)", path.stem)
        if label is None:
            raise ValueError(
                f"Ambiguous best correlation checkpoints in {run}: "
                f"{path.name} lacks an epoch or validation score."
            )
        epoch, value = label.groups()
        candidates[path] = float(value)
        score = recorded_scores.get(int(epoch))
        if score is not None and round(score, len(value.partition(".")[2])) == candidates[path]:
            exact[path] = score
    scores = exact if len(exact) == len(matches) else candidates
    best_score = max(scores.values())
    winners = [path for path, score in scores.items() if score == best_score]
    if len(winners) != 1:
        raise ValueError(
            f"Ambiguous best correlation checkpoints in {run}: "
            "multiple checkpoints share the top validation score."
        )
    return winners[0]


def find_last_checkpoint(run_dir: Path | str) -> Path | None:
    checkpoints_dir = Path(run_dir) / "checkpoints"
    if checkpoints_dir.is_dir():
        found = find_latest_epoch_checkpoint(checkpoints_dir)
        if found is not None:
            return found
    return find_latest_epoch_checkpoint(run_dir)


def assert_saved_epoch_matches_log(saved_epoch: int, logged_epoch: int) -> None:
    """Fail when the saved final checkpoint is not the last logged epoch.

    Args:
        saved_epoch (int): ``epoch`` stored inside the ``last-epoch`` checkpoint.
        logged_epoch (int): Maximum ``epoch`` in the training metrics.

    Raises:
        RuntimeError: The checkpoint does not match the end of the log.
    """
    if int(saved_epoch) != int(logged_epoch):
        raise RuntimeError(
            f"Saved checkpoint epoch {saved_epoch} does not match "
            f"the last logged epoch {logged_epoch}."
        )


def find_named_checkpoint(run_dir: Path | str, checkpoint_name: str) -> Path | None:
    """Resolve ``best-corr`` or ``last`` inside a run directory.

    Args:
        run_dir (Path | str): Experiment run directory.
        checkpoint_name (str): ``best-corr`` or ``last``.

    Returns:
        Path | None: Checkpoint file, or ``None`` when it is missing.
    """
    if checkpoint_name == "best-corr":
        return find_best_corr_checkpoint(run_dir)
    if checkpoint_name == "last":
        return find_last_checkpoint(run_dir)
    raise ValueError(f"Unsupported checkpoint name: {checkpoint_name}")


def checkpoint_output_dir(run_dir: Path | str, checkpoint_name: str) -> Path:
    """Both checkpoint roles share a directory and use distinct filenames."""
    if checkpoint_name not in {"best-corr", "last"}:
        raise ValueError(f"Unsupported checkpoint name: {checkpoint_name}")
    return Path(run_dir) / "analysis"


def load_experiment_metrics(metrics_path: Path | str) -> pd.DataFrame:
    return pd.read_csv(metrics_path)


def format_loss_title(config: TrainConfig | None) -> str:
    """Format the loss-panel title with the loss name and its hyperparameters."""
    if config is None:
        return "Loss"
    if config.loss_name == "mse":
        return "MSE"
    if config.loss_name == "peak_weighted_mse":
        return f"Peak-weighted MSE (peak_weight={config.peak_weight:g})"
    if config.loss_name == "peak_weighted_mse_corr":
        return (
            f"Peak-weighted MSE + Corr "
            f"(peak_weight={config.peak_weight:g}, corr_weight={config.corr_weight:g})"
        )
    if config.loss_name == "brain_masked_mse":
        return "Brain-masked MSE"
    if config.loss_name == "brain_masked_peak_weighted_mse":
        return f"Brain-masked peak-weighted MSE (peak_weight={config.peak_weight:g})"
    if config.loss_name == "brain_masked_peak_weighted_mse_corr":
        return (
            f"Brain-masked peak-weighted MSE + Corr "
            f"(peak_weight={config.peak_weight:g}, corr_weight={config.corr_weight:g})"
        )
    return config.loss_name


def plot_learning_curves(
    metrics: pd.DataFrame,
    *,
    first_epoch: int = 2,
    title: str | None = None,
    config: TrainConfig | None = None,
    output_path: Path | str | None = None,
) -> Figure:
    """Plot train/val loss and Pearson curves from epoch 2 onward."""
    if "epoch" in metrics:
        metrics = metrics.loc[metrics["epoch"] >= first_epoch]
    train_loss_col = "train/loss" if "train/loss" in metrics.columns else "train/mse"
    val_loss_col = "val/loss" if "val/loss" in metrics.columns else "val/mse"
    train_metrics = (
        metrics.dropna(subset=[train_loss_col]).sort_values("epoch")
        if train_loss_col in metrics.columns
        else metrics.iloc[0:0]
    )
    validation_metrics = (
        metrics.dropna(subset=[val_loss_col]).sort_values("epoch")
        if val_loss_col in metrics.columns
        else metrics.iloc[0:0]
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharex=True)

    if not train_metrics.empty:
        axes[0].plot(
            train_metrics["epoch"], train_metrics[train_loss_col], label="train"
        )
    if not validation_metrics.empty:
        axes[0].plot(
            validation_metrics["epoch"],
            validation_metrics[val_loss_col],
            label="validation",
        )
        best_loss_row = validation_metrics.loc[
            validation_metrics[val_loss_col].idxmin()
        ]
        axes[0].axvline(
            best_loss_row["epoch"],
            color="0.35",
            linestyle="--",
            linewidth=1,
            label=f"best val loss (epoch {int(best_loss_row['epoch'])})",
        )
        loss_values = [float(validation_metrics[val_loss_col].max())]
        if not train_metrics.empty:
            loss_values.append(float(train_metrics[train_loss_col].max()))
        if max(loss_values) > 0:
            axes[0].set_ylim(0, max(loss_values) * 1.35)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(format_loss_title(config), fontsize=14)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=10)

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
                label=f"best validation r (epoch {int(best_corr_row['epoch'])})",
            )
    axes[1].axhline(0, color="0.7", linewidth=0.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pearson r")
    axes[1].set_title("Correlation", fontsize=14)
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(fontsize=10)

    right_epoch = max(first_epoch + 1, axes[0].get_xlim()[1])
    axes[0].set_xlim(0, right_epoch)
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ticks = axes[0].get_xticks()

    # Reserve at least 4% of the axis for the empty interval before the
    # first plotted epoch. Keep the scale linear over the data.
    start_width = (right_epoch - first_epoch) / 24
    if start_width > first_epoch:
        start_scale = start_width / first_epoch
        offset = start_width - first_epoch
        axes[0].set_xscale(
            "function",
            functions=(
                lambda epoch: np.where(
                    epoch <= first_epoch, epoch * start_scale, epoch + offset
                ),
                lambda position: np.where(
                    position <= start_width, position / start_scale, position - offset
                ),
            ),
        )
        for axis in axes:
            axis.set_xlabel(f"Epoch (0–{first_epoch} interval widened)")
    axes[0].set_xticks(
        [0, first_epoch, *ticks[(ticks > first_epoch) & (ticks <= right_epoch)]]
    )

    for axis in axes:
        axis.xaxis.label.set_size(12)
        axis.yaxis.label.set_size(12)
        axis.tick_params(labelsize=11)
        axis.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=15)
    fig.tight_layout(pad=0.7)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.08)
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


PEAK_COUNT_BIN_EDGES = (1, 2, 3, 4, 5, 6, 11, 21, 51)
PEAK_COUNT_BIN_LABELS = (
    "1",
    "2",
    "3",
    "4",
    "5",
    "6-10",
    "11-20",
    "21-50",
    "51+",
)


def group_correlations_by_peak_count(
    correlations: np.ndarray,
    peak_counts: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    """Group Pearson r by how many peaks fell inside the MNI grid.

    Bins are 1, 2, 3, 4, 5, 6-10, 11-20, 21-50, and 51+. Counts below 1
    are kept in a separate ``<1`` group. Empty bins are omitted.

    Args:
        correlations (np.ndarray): One Pearson r per experiment block.
        peak_counts (np.ndarray): In-grid peak counts, same order and length.

    Returns:
        list[tuple[str, np.ndarray]]: Bin label and the correlations in that bin.
    """
    correlation_values = np.asarray(correlations, dtype=np.float64).reshape(-1)
    counts = np.asarray(peak_counts).reshape(-1)
    if correlation_values.shape != counts.shape:
        raise ValueError(
            "correlations and peak_counts must have the same length, "
            f"got {correlation_values.size} and {counts.size}"
        )
    bin_index = np.digitize(counts, PEAK_COUNT_BIN_EDGES, right=False)
    groups: list[tuple[str, np.ndarray]] = []
    below_one = bin_index == 0
    if np.any(below_one):
        groups.append(("<1", correlation_values[below_one]))
    for label_index, label in enumerate(PEAK_COUNT_BIN_LABELS, start=1):
        in_bin = bin_index == label_index
        if np.any(in_bin):
            groups.append((label, correlation_values[in_bin]))
    return groups


def count_peak_bins(peak_counts: np.ndarray) -> list[tuple[str, int]]:
    """Count blocks in each in-grid peak bin.

    Bins match ``group_correlations_by_peak_count``. Empty bins are omitted.

    Args:
        peak_counts (np.ndarray): In-grid peak counts, one per block.

    Returns:
        list[tuple[str, int]]: Bin label and how many blocks fell in it.
    """
    counts = np.asarray(peak_counts).reshape(-1)
    placeholder = np.zeros(counts.shape, dtype=np.float64)
    return [
        (label, int(values.size))
        for label, values in group_correlations_by_peak_count(placeholder, counts)
    ]


def plot_correlation_by_peak_count(
    correlations: np.ndarray,
    peak_counts: np.ndarray,
    *,
    title: str | None = None,
    output_path: Path | str | None = None,
) -> Figure:
    """Box plot of Pearson r against in-grid peak count.

    Each box is the correlation distribution for one peak-count bin. The x
    tick shows the bin and how many blocks fell in it.

    Args:
        correlations (np.ndarray): One Pearson r per experiment block.
        peak_counts (np.ndarray): In-grid peak counts, same order and length.
        title (str | None): Figure title.
        output_path (Path | str | None): Optional PNG path.

    Returns:
        Figure: Matplotlib figure.
    """
    groups = group_correlations_by_peak_count(correlations, peak_counts)
    fig, axis = plt.subplots(figsize=(9, 4.5))
    if groups:
        axis.boxplot(
            [values for _, values in groups],
            showfliers=False,
        )
        axis.set_xticks(range(1, len(groups) + 1))
        axis.set_xticklabels(
            [f"{label}\nn={values.size}" for label, values in groups]
        )
    axis.axhline(0, color="0.7", linewidth=0.8)
    axis.set_xlabel("Peaks in grid")
    axis.set_ylabel("Pearson r")
    axis.set_title(title or "Pearson r by peak count")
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
    return correlation_path, write_prediction_range_table(prediction_rows, output)


def write_prediction_range_table(
    prediction_rows: list[SplitPredictionRange], output_dir: Path | str
) -> Path:
    """Write the existing prediction-range report independently of correlations."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "prediction_range.csv"
    _pivot_split_table(
        [row.model_dump() for row in prediction_rows],
        [("min", "min"), ("max", "max"), ("mean", "mean")],
    ).to_csv(prediction_path, index=False)
    return prediction_path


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
def score_split_with_validity(
    module,
    dataloader: DataLoader,
    *,
    experiment_name: str,
    split: str,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, SplitPredictionRange]:
    """Run a split and return Pearson scores, their validity, and prediction range.

    Args:
        module: Lightning module with ``brain_mask`` and a ``model``.
        dataloader (DataLoader): Batches with ``input_ids``, ``attention_mask``,
            and ``target``.
        experiment_name (str): Experiment name stored on the range row.
        split (str): Split name stored on the range row.
        device (torch.device | None): Device for inference. Defaults to the
            module device.

    Returns:
        tuple: Per-sample scores, a matching validity array, and prediction stats.
    """
    module.eval()
    target_device = device or next(module.parameters()).device
    module.to(target_device)
    correlations: list[np.ndarray] = []
    validity: list[np.ndarray] = []
    prediction_min = float("inf")
    prediction_max = float("-inf")
    prediction_sum = 0.0
    prediction_count = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(target_device)
        attention_mask = batch["attention_mask"].to(target_device)
        target = batch["target"].to(target_device)
        prediction = module.model(input_ids, attention_mask)
        batch_correlations, batch_validity = pearson_correlations_with_validity(
            prediction, target, module.brain_mask
        )
        correlations.append(batch_correlations.detach().cpu().numpy())
        validity.append(batch_validity.detach().cpu().numpy())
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
    valid_values = np.concatenate(validity) if validity else np.zeros(0, dtype=bool)
    return correlation_values, valid_values, prediction_range


def score_split(
    module,
    dataloader: DataLoader,
    *,
    experiment_name: str,
    split: str,
    device: torch.device | None = None,
) -> tuple[np.ndarray, SplitPredictionRange]:
    correlations, _, prediction_range = score_split_with_validity(
        module, dataloader, experiment_name=experiment_name, split=split, device=device
    )
    return correlations, prediction_range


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


def zero_outside_brain_for_plot(
    volumes: np.ndarray, brain_mask: np.ndarray | None
) -> np.ndarray:
    """Set predicted voxels outside the brain to zero before plotting.

    Args:
        volumes (np.ndarray): One map or a batch of maps.
        brain_mask (np.ndarray | None): Mask broadcastable onto each map.
            ``None`` leaves the values unchanged.

    Returns:
        np.ndarray: Copy of ``volumes`` with outside-brain voxels set to 0.
    """
    maps = np.array(volumes, dtype=np.float32, copy=True)
    if brain_mask is None:
        return maps
    return maps * np.asarray(brain_mask, dtype=np.float32)


def predicted_map_file_stem(sample_index: int, title: str) -> str:
    """Build a filesystem-safe stem from a sample index and title.

    Args:
        sample_index (int): Position of the sample in the plotted batch.
        title (str): Contrast or experiment text used as the figure title.

    Returns:
        str: Stem such as ``00_false_belief_tale_vs_mechanistic_tale``.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    slug = slug[:60].rstrip("_") or "sample"
    return f"{sample_index:02d}_{slug}"


def plot_predicted_maps(
    volumes: np.ndarray,
    titles: list[str],
    *,
    output_path: Path | str | None = None,
    max_title_length: int = 60,
    brain_mask: np.ndarray | None = None,
) -> list:
    """Plot each predicted map as a nilearn glass brain and ortho stat map.

    Color limits are shared across the batch. ``vmax`` is the batch maximum so
    low-amplitude predictions stay visible; threshold is 0.15 of that max,
    matching the sandbox 0.15 cutoff on a 0-1 scale. Voxels outside
    ``brain_mask`` are drawn as 0.

    ``output_path`` is a directory. Each sample is written as
    ``{index}_{title}_glass_brain.png`` and ``{index}_{title}_ortho.png``.
    """
    import nibabel as nib
    from nilearn import plotting

    from src.maps.activation_volume import cropped_mni_affine

    maps = zero_outside_brain_for_plot(volumes, brain_mask)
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
    output_dir = None
    if output_path is not None:
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
    displays = []
    for sample_index, image in enumerate(images):
        raw_title = (
            titles[sample_index]
            if sample_index < len(titles)
            else f"sample {sample_index}"
        )
        title = raw_title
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
        ortho_display = None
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
        if output_dir is not None:
            file_stem = predicted_map_file_stem(sample_index, raw_title)
            glass_display.savefig(
                output_dir / f"{file_stem}_glass_brain.png",
                dpi=150,
            )
            if ortho_display is not None:
                ortho_display.savefig(
                    output_dir / f"{file_stem}_ortho.png",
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
