"""Write external-benchmark tables and figures."""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from scipy import stats

from src.benchmark.metrics import (
    DICE_FRACTIONS,
    dice_at_fractions,
    dice_coefficient,
    overlap_label_volume,
    pairwise_matching_accuracy,
    top_k_binary_mask,
)
from src.benchmark.schemas import ContrastRegistryEntry, PerContrastScore, ReliabilityRow
from src.benchmark.space import array_to_cropped_nifti

logger = logging.getLogger(__name__)

_BASELINE_MODEL_NAMES = {
    "text2brain",
    "ngohgia_text2brain",
    "official_text2brain",
    "neuroquery",
    "neurosynth",
    "mean_train_map",
}
_CURVE_COLORS = {
    "IBC contrast": "#9e9e9e",
    "Exp2Brain": "#5c6bc0",
    "Text2Brain": "#c2185b",
    "NeuroQuery": "#f4c430",
    "Neurosynth": "#e67e22",
}
_GLASS_TITLES = {
    "exp2brain": "Exp2Brain",
    "text2brain": "Text2Brain",
    "hcp_target": "HCP target",
    "neuroquery": "NeuroQuery",
    "neurosynth": "Neurosynth",
    "mean_train_map": "Mean train map",
}
_OVERLAP_COLORS = ("#2166ac", "#d73027", "#fee08b")
_OVERLAP_CMAP = ListedColormap(_OVERLAP_COLORS)
_INTENSITY_CMAP = "plasma"
_FSAVERAGE_MESHES = None


def scores_frame(scores: list[PerContrastScore]) -> pd.DataFrame:
    """Convert per-contrast scores to a table."""
    return pd.DataFrame([score.model_dump() for score in scores])


def write_score_tables(
    scores: list[PerContrastScore],
    reliability: list[ReliabilityRow],
    output_dir: Path,
) -> None:
    """Write the per-contrast and reliability CSV files.

    Args:
        scores (list[PerContrastScore]): Model scores.
        reliability (list[ReliabilityRow]): IBC–HCP reliability rows.
        output_dir (Path): Benchmark output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_frame(scores).to_csv(output_dir / "per_contrast_scores.csv", index=False)
    pd.DataFrame([row.model_dump() for row in reliability]).to_csv(
        output_dir / "reliability_by_contrast.csv",
        index=False,
    )


def _mean(values: list[float]) -> float | None:
    finite = [value for value in values if value is not None and np.isfinite(value)]
    if not finite:
        return None
    return float(np.mean(finite))


def mean_between_query_correlation(
    predictions: dict[str, np.ndarray],
    brain_mask: np.ndarray,
) -> float | None:
    """Average correlation between a model's maps for different queries.

    Args:
        predictions (dict[str, np.ndarray]): Successful maps keyed by contrast id.
        brain_mask (np.ndarray): Shared brain mask.

    Returns:
        float | None: Mean off-diagonal correlation. ``1`` means every query
        produced the same map. ``None`` when fewer than two maps can be compared.
    """
    mask = np.asarray(brain_mask, dtype=bool)
    vectors: list[np.ndarray] = []
    for volume in predictions.values():
        array = np.asarray(volume, dtype=np.float64)
        if array.shape != mask.shape:
            continue
        flat = array[mask]
        centered = flat - flat.mean()
        norm = float(np.linalg.norm(centered))
        if not np.isfinite(norm) or norm == 0:
            continue
        vectors.append(centered / norm)
    if len(vectors) < 2:
        return None
    correlations = np.stack(vectors) @ np.stack(vectors).T
    off_diagonal = correlations[~np.eye(len(correlations), dtype=bool)]
    return float(np.mean(off_diagonal))


def summarize_model(
    model_name: str,
    scores: list[PerContrastScore],
    reliable_ids: set[str],
    predictions: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    brain_mask: np.ndarray,
) -> dict:
    """Mean Dice AUC, Pearson r, and pairwise accuracy for one model.

    Args:
        model_name (str): Predictor name.
        scores (list[PerContrastScore]): All model scores.
        reliable_ids (set[str]): Above-mean IBC–HCP contrasts.
        predictions (dict[str, np.ndarray]): Successful prediction maps.
        targets (dict[str, np.ndarray]): HCP targets.
        brain_mask (np.ndarray): Shared brain mask.

    Returns:
        dict: Summary fields for ``summary.json``.
    """
    model_scores = [score for score in scores if score.model == model_name]
    reliable_scores = [score for score in model_scores if score.contrast_id in reliable_ids]
    paired_ids = [
        score.contrast_id
        for score in model_scores
        if not score.failed and score.contrast_id in predictions and score.contrast_id in targets
    ]
    pairwise = None
    if len(paired_ids) >= 2:
        pairwise = pairwise_matching_accuracy(
            np.stack([predictions[contrast_id] for contrast_id in paired_ids]),
            np.stack([targets[contrast_id] for contrast_id in paired_ids]),
            brain_mask,
        )
    return {
        "mean_dice_auc_all": _mean([score.dice_auc for score in model_scores]),
        "mean_dice_auc_reliable": _mean([score.dice_auc for score in reliable_scores]),
        "mean_pearson_all": _mean(
            [score.pearson_r for score in model_scores if score.pearson_r is not None]
        ),
        "mean_pearson_reliable": _mean(
            [score.pearson_r for score in reliable_scores if score.pearson_r is not None]
        ),
        "pairwise_accuracy": pairwise,
        "mean_between_query_corr": mean_between_query_correlation(
            {contrast_id: predictions[contrast_id] for contrast_id in paired_ids},
            brain_mask,
        ),
        "n_failed": sum(score.failed for score in model_scores),
        "n_contrasts": len(model_scores),
        "n_reliable": len(reliable_scores),
    }


def paired_tests(
    reference_model: str,
    scores: list[PerContrastScore],
    other_models: list[str],
) -> dict[str, dict[str, float | None]]:
    """Paired t-tests of Dice AUC between the reference model and each baseline.

    Args:
        reference_model (str): Model whose scores are the first sample.
        scores (list[PerContrastScore]): All scores.
        other_models (list[str]): Models to compare against.

    Returns:
        dict: ``t`` and ``p`` for each comparison.
    """
    by_model: dict[str, dict[str, float]] = {}
    for score in scores:
        by_model.setdefault(score.model, {})[score.contrast_id] = score.dice_auc
    tests: dict[str, dict[str, float | None]] = {}
    reference = by_model.get(reference_model, {})
    for model_name in other_models:
        if model_name == reference_model:
            continue
        other = by_model.get(model_name, {})
        shared = sorted(set(reference) & set(other))
        if len(shared) < 2:
            tests[model_name] = {"t": None, "p": None, "n": len(shared)}
            continue
        reference_values = [reference[contrast_id] for contrast_id in shared]
        other_values = [other[contrast_id] for contrast_id in shared]
        result = stats.ttest_rel(reference_values, other_values)
        tests[model_name] = {
            "t": float(result.statistic),
            "p": float(result.pvalue),
            "n": len(shared),
        }
    return tests


def write_summary(
    scores: list[PerContrastScore],
    reliability: list[ReliabilityRow],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    brain_mask: np.ndarray,
    reference_model: str,
    output_dir: Path,
) -> dict:
    """Write ``summary.json``.

    Args:
        scores (list[PerContrastScore]): Per-contrast scores.
        reliability (list[ReliabilityRow]): Reliability rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        brain_mask (np.ndarray): Shared brain mask.
        reference_model (str): Model used as the paired-test reference.
        output_dir (Path): Benchmark output directory.

    Returns:
        dict: The summary payload.
    """
    reliable_ids = {row.contrast_id for row in reliability if row.reliable}
    model_names = list(dict.fromkeys(score.model for score in scores))
    payload = {
        "reference_model": reference_model,
        "n_contrasts_with_reliability": len(reliability),
        "n_reliable": len(reliable_ids),
        "reliability_mean_dice_auc": _mean([row.dice_auc for row in reliability]),
        "models": {
            model_name: summarize_model(
                model_name,
                scores,
                reliable_ids,
                predictions_by_model.get(model_name, {}),
                targets,
                brain_mask,
            )
            for model_name in model_names
        },
        "paired_tests_vs_reference": paired_tests(
            reference_model,
            scores,
            [model_name for model_name in model_names if model_name != reference_model],
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


_BOXPLOT_COLORS = {
    "exp2brain": "#5c6bc0",
    "text2brain": "#c2185b",
    "neuroquery": "#f4c430",
    "neurosynth": "#e67e22",
    "mean_train_map": "#8d6e63",
}
_DISTRIBUTION_MODEL_ORDER = ("text2brain", "neuroquery", "neurosynth", "mean_train_map")
_THRESHOLD_FRACTIONS = (0.10, 0.20, 0.30)
_LARGE_TITLE_FONTSIZE = 16
_LARGE_CAPTION_FONTSIZE = 14
_BRAIN_ZOOM = 1.5


def _display_name(model_name: str) -> str:
    return _GLASS_TITLES.get(model_name, model_name)


def _format_p_value(p_value: float | None) -> str:
    """Format a paired-test p-value in scientific notation."""
    if p_value is None or not np.isfinite(p_value):
        return ""
    if p_value <= 0.0:
        return r"$p = 0$"
    exponent = int(np.floor(np.log10(p_value)))
    mantissa = p_value / (10.0 ** exponent)
    return rf"$p = {mantissa:.2f}\times 10^{{{exponent}}}$"


def _distribution_model_order(
    reference_model: str,
    scores: list[PerContrastScore],
) -> list[str]:
    present = list(dict.fromkeys(score.model for score in scores))
    ordered = [reference_model] if reference_model in present else []
    for model_name in _DISTRIBUTION_MODEL_ORDER:
        if model_name in present and model_name not in ordered:
            ordered.append(model_name)
    for model_name in present:
        if model_name not in ordered:
            ordered.append(model_name)
    return ordered


def plot_dice_auc_distribution(
    scores: list[PerContrastScore],
    paired: dict[str, dict[str, float | None]],
    reference_model: str,
    output_path: Path,
    *,
    seed_label: str | None = None,
) -> None:
    """Horizontal box-and-strip plot of per-contrast Dice AUC.

    The reference model is the top row and has no p-value. Each other row is
    annotated with the supplied unadjusted paired-sample t-test p-value.
    For a seed aggregate, the caller also supplies the paired contrast counts.

    Args:
        scores (list[PerContrastScore]): Per-contrast Dice AUC scores.
        paired: ``t`` and ``p`` for each model compared with the reference.
        reference_model (str): Model drawn on the top row.
        output_path (Path): PNG destination.
        seed_label: Label for a seed-averaged analysis. Omit for a single run.
    """
    series: list[tuple[str, list[float]]] = []
    for model_name in _distribution_model_order(reference_model, scores):
        values = [
            score.dice_auc
            for score in scores
            if score.model == model_name and np.isfinite(score.dice_auc)
        ]
        if values:
            series.append((model_name, values))
    if not series:
        return
    positions = list(range(len(series) - 1, -1, -1))
    figure, axis = plt.subplots(figsize=(8.4, 0.54 * len(series) + 1.18))
    figure.subplots_adjust(left=0.19, right=0.77, top=0.81 if seed_label else 0.87, bottom=0.18)
    if seed_label:
        figure.suptitle(f"HCP Dice AUC across contrasts  ·  {seed_label}", fontsize=11, y=0.97)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#d3d3d3", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#b0b0b0")
    boxplot = axis.boxplot(
        [values for _, values in series],
        orientation="horizontal",
        positions=positions,
        widths=0.72,
        patch_artist=True,
        showfliers=False,  # The point layer already includes every outlier.
        medianprops={"color": "#424242", "linewidth": 1.4},
        whiskerprops={"color": "#616161", "linewidth": 1.0},
        capprops={"color": "#616161", "linewidth": 1.0},
        boxprops={"linewidth": 0.6, "edgecolor": "#424242"},
    )
    generator = np.random.default_rng(0)
    all_values: list[float] = []
    for patch, (model_name, values), position in zip(boxplot["boxes"], series, positions):
        patch.set_facecolor(_BOXPLOT_COLORS.get(model_name, "#90a4ae"))
        patch.set_alpha(0.9)
        jitter = generator.uniform(-0.095, 0.095, size=len(values))
        axis.scatter(
            values,
            np.full(len(values), position) + jitter,
            s=15,
            c="black",
            alpha=0.34,
            linewidths=0,
            zorder=3,
        )
        all_values.extend(values)
    low = min(all_values)
    high = max(all_values)
    span = high - low if high > low else 0.05
    axis.set_xlim(min(0.0, low) - 0.04 * span, high + 0.045 * span)
    axis.set_ylim(-0.5, len(series) - 0.5)
    axis.xaxis.set_major_locator(MultipleLocator(0.02))
    heading = (
        "Paired $t$-test · unadjusted" if seed_label
        else "Paired $t$-test vs. " + _display_name(reference_model)
    )
    axis.text(1.04, 1.025, heading,
              transform=axis.transAxes, fontsize=9, color="#4f4f4f", clip_on=False)
    for (model_name, _values), position in zip(series, positions):
        if model_name == reference_model:
            continue
        comparison = paired.get(model_name, {})
        p_label = _format_p_value(comparison.get("p"))
        if seed_label and p_label and comparison.get("n") is not None:
            p_label += rf"  $(n={comparison['n']})$"
        if not p_label:
            continue
        axis.text(
            1.04,
            position,
            p_label,
            transform=axis.get_yaxis_transform(),
            clip_on=False,
            ha="left",
            va="center",
            fontsize=10,
            color="#424242",
        )
    axis.set_yticks(positions)
    axis.set_yticklabels([_display_name(model_name) for model_name, _ in series], fontsize=11)
    axis.set_xlabel("Dice AUC")
    axis.tick_params(axis="both", length=0, pad=4)
    axis.tick_params(axis="x", labelsize=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=240, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


def plot_reliable_dice(
    scores: list[PerContrastScore],
    reliability: list[ReliabilityRow],
    output_path: Path,
    *,
    seed_label: str | None = None,
    exp2brain_sd: dict[str, float] | None = None,
) -> None:
    """Bar chart of Dice AUC on the reliable contrasts, sorted by IBC–HCP agreement.

    The first series is the IBC–HCP Dice AUC itself, so the reliability ceiling
    sits next to each model.

    Args:
        scores (list[PerContrastScore]): Per-contrast scores.
        reliability (list[ReliabilityRow]): Reliability rows.
        output_path (Path): PNG destination.
        seed_label: Label for a seed-averaged analysis.
        exp2brain_sd: Sample SD across seeds by contrast, used for error bars.
    """
    reliable = [row for row in reliability if row.reliable]
    reliable.sort(key=lambda row: row.dice_auc, reverse=True)
    if not reliable:
        return
    contrast_ids = [row.contrast_id for row in reliable]
    labels = [row.query_text for row in reliable]
    model_names = ["IBC contrast", *_distribution_model_order("exp2brain", scores)]
    lookup = {(score.model, score.contrast_id): score.dice_auc for score in scores}
    ibc_dice = {row.contrast_id: row.dice_auc for row in reliable}
    positions = np.arange(len(contrast_ids))
    width = 0.8 / max(len(model_names), 1)
    size = (max(14, len(contrast_ids) * 0.72), 6.1) if seed_label else (14, 6.4)
    figure, axis = plt.subplots(figsize=size)
    default_colors = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    color_index = 0
    has_missing = False
    for model_index, model_name in enumerate(model_names):
        if model_name == "IBC contrast":
            heights = [ibc_dice[contrast_id] for contrast_id in contrast_ids]
            color = "#9e9e9e"
        else:
            missing_value = np.nan if seed_label else 0.0
            heights = [lookup.get((model_name, contrast_id), missing_value) for contrast_id in contrast_ids]
            default = default_colors[color_index % len(default_colors)]
            color = _BOXPLOT_COLORS.get(model_name, default) if seed_label else default
            color_index += 1
        x = positions + model_index * width
        sd = (
            [exp2brain_sd[c] for c in contrast_ids]
            if exp2brain_sd is not None and model_name == "exp2brain" else None
        )
        label = "Exp2Brain (mean ± 1 SD)" if sd is not None else _display_name(model_name)
        axis.bar(
            x,
            heights,
            width=width,
            label=label,
            color=color,
            yerr=sd,
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#272727"},
        )
        if seed_label:
            missing = ~np.isfinite(heights)
            if np.any(missing):
                has_missing = True
                axis.scatter(x[missing], np.full(missing.sum(), 0.003), marker="x",
                             s=22, color="#424242", linewidths=1.2, zorder=4)
    axis.set_xticks(positions + width * (len(model_names) - 1) / 2)
    axis.set_xticklabels(labels, rotation=55 if seed_label else 70, ha="right", fontsize=9 if seed_label else 8)
    axis.set_ylabel("Dice AUC")
    if seed_label:
        figure.suptitle(f"Dice AUC on {len(reliable)} reliable HCP contrasts  ·  {seed_label}", y=0.98, fontsize=13)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e2e2e2", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(-0.35, len(reliable) - 1 + len(model_names) * width + 0.25)
        handles, labels = axis.get_legend_handles_labels()
        if has_missing:
            handles.append(Line2D([], [], marker="x", color="#424242", linestyle="none"))
            labels.append("No prediction")
        axis.legend(handles, labels, fontsize=9, frameon=False, loc="lower center",
                    bbox_to_anchor=(0.5, 1.01), ncols=len(handles))
    else:
        axis.set_title("Dice AUC on above-mean IBC–HCP contrasts")
        axis.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220 if seed_label else 150, bbox_inches="tight")
    plt.close(figure)


def plot_threshold_montages(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
    contrast_ids: set[str],
) -> None:
    """Save one threshold-by-model surface grid for each selected contrast.

    Rows are the 10%, 20%, and 30% top-k levels. Columns are the HCP target,
    the IBC group map, and each model. The HCP column is labeled with the
    threshold. Every other column is labeled with Dice against the HCP map.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        ibc_maps (dict[str, np.ndarray]): IBC group maps.
        output_dir (Path): Directory that will contain ``qualitative/``.
        brain_mask (np.ndarray): Shared brain mask.
        contrast_ids (set[str]): Contrasts to draw.
    """
    for entry in entries:
        if entry.contrast_id not in contrast_ids or entry.contrast_id not in targets:
            continue
        contrast_dir = output_dir / "qualitative" / entry.contrast_id.lower()
        contrast_dir.mkdir(parents=True, exist_ok=True)
        _draw_threshold_montage(
            entry.query_text,
            _comparison_columns(entry, predictions_by_model, targets, ibc_maps),
            targets[entry.contrast_id],
            brain_mask,
            contrast_dir / "threshold_montage.png",
        )


def plot_contrast_threshold_summaries(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
    contrast_ids: list[str],
) -> None:
    """Save one brain grid per threshold for the selected contrasts.

    Each contrast has an intensity row and a color-coded overlap row. The three
    files show the 10%, 20%, and 30% thresholds.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        ibc_maps (dict[str, np.ndarray]): IBC group maps.
        output_dir (Path): Directory that will contain ``qualitative/``.
        brain_mask (np.ndarray): Shared brain mask.
        contrast_ids (list[str]): Contrasts in display order.
    """
    by_id = {entry.contrast_id: entry for entry in entries}
    selected = [
        by_id[contrast_id]
        for contrast_id in contrast_ids
        if contrast_id in by_id and contrast_id in targets
    ]
    if not selected:
        return
    qualitative_dir = output_dir / "qualitative"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    for fraction in _THRESHOLD_FRACTIONS:
        percent = int(round(fraction * 100))
        _draw_contrast_summary(
            selected,
            predictions_by_model,
            targets,
            ibc_maps,
            brain_mask,
            fraction,
            qualitative_dir / f"contrasts_dice_{percent}.png",
        )


def plot_surface_montages(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
    contrast_ids: set[str],
) -> None:
    """Save a lateral surface montage for each selected contrast.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        ibc_maps (dict[str, np.ndarray]): IBC group maps.
        output_dir (Path): Directory that will contain ``qualitative/``.
        brain_mask (np.ndarray): Shared brain mask.
        contrast_ids (set[str]): Contrasts to draw.
    """
    for entry in entries:
        if entry.contrast_id not in contrast_ids or entry.contrast_id not in targets:
            continue
        columns = _surface_columns(entry, predictions_by_model, targets, ibc_maps)
        contrast_dir = output_dir / "qualitative" / entry.contrast_id.lower()
        contrast_dir.mkdir(parents=True, exist_ok=True)
        _draw_surface_montage(
            entry.query_text,
            columns,
            targets[entry.contrast_id],
            brain_mask,
            contrast_dir / "surface_montage.png",
        )


def plot_dice_overlaps(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
    contrast_ids: set[str],
) -> None:
    """Save a Dice curve and overlap montage for each selected contrast.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        ibc_maps (dict[str, np.ndarray]): IBC group maps.
        output_dir (Path): Directory that will contain ``qualitative/``.
        brain_mask (np.ndarray): Shared brain mask.
        contrast_ids (set[str]): Contrasts to draw.
    """
    for entry in entries:
        if entry.contrast_id not in contrast_ids or entry.contrast_id not in targets:
            continue
        contrast_dir = output_dir / "qualitative" / entry.contrast_id.lower()
        contrast_dir.mkdir(parents=True, exist_ok=True)
        _draw_dice_overlap(
            entry,
            predictions_by_model,
            targets[entry.contrast_id],
            ibc_maps.get(entry.contrast_id),
            brain_mask,
            contrast_dir / "dice_overlap.png",
        )


def _surface_columns(
    entry: ContrastRegistryEntry,
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
) -> list[tuple[str, np.ndarray | None]]:
    columns: list[tuple[str, np.ndarray | None]] = [
        ("HCP target", targets[entry.contrast_id])
    ]
    columns.append(("IBC contrast", ibc_maps.get(entry.contrast_id)))
    for model_name, model_maps in predictions_by_model.items():
        if model_name in _BASELINE_MODEL_NAMES:
            continue
        volume = model_maps.get(entry.contrast_id)
        if volume is not None:
            columns.append(("Exp2Brain", volume))
    named_baselines = (
        ("text2brain", "Text2Brain"),
        ("neurosynth", "Neurosynth"),
        ("neuroquery", "NeuroQuery"),
    )
    for model_name, title in named_baselines:
        volume = predictions_by_model.get(model_name, {}).get(entry.contrast_id)
        columns.append((title, volume))
    return columns


def _comparison_columns(
    entry: ContrastRegistryEntry,
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
) -> list[tuple[str, np.ndarray | None, bool]]:
    """Columns for a threshold grid: title, volume, and whether to print Dice.

    The HCP target is first and is labeled with the threshold instead of Dice.
    """
    columns: list[tuple[str, np.ndarray | None, bool]] = [
        ("HCP target", targets[entry.contrast_id], False),
        ("IBC contrast", ibc_maps.get(entry.contrast_id), True),
    ]
    for model_name, model_maps in predictions_by_model.items():
        if model_name in _BASELINE_MODEL_NAMES:
            continue
        volume = model_maps.get(entry.contrast_id)
        if volume is not None:
            columns.append(("Exp2Brain", volume, True))
    for model_name, title in (
        ("text2brain", "Text2Brain"),
        ("neurosynth", "Neurosynth"),
        ("neuroquery", "NeuroQuery"),
    ):
        volume = predictions_by_model.get(model_name, {}).get(entry.contrast_id)
        columns.append((title, volume, True))
    return columns


def _draw_surface_montage(
    query_text: str,
    columns: list[tuple[str, np.ndarray | None]],
    target: np.ndarray,
    brain_mask: np.ndarray,
    output_path: Path,
) -> None:
    from nilearn import plotting

    n_columns = max(len(columns), 1)
    figure = plt.figure(figsize=(2.45 * n_columns, 2.38))
    grid = figure.add_gridspec(
        2,
        n_columns,
        height_ratios=[0.22, 1.0],
        wspace=0.02,
        hspace=0.0,
        left=0.005,
        right=0.995,
        top=0.86,
        bottom=0.02,
    )
    dice_scores = _dice_scores_for_row(columns, target, brain_mask, 0.10)
    for column_index, (title, volume) in enumerate(columns):
        _draw_column_header(figure, grid[0, column_index], title)
        cell = grid[1, column_index]
        caption = _dice_caption(dice_scores.get(title)) if title != "HCP target" else ""
        if volume is None:
            _draw_missing_panel(figure, cell, "", caption, message=_missing_map_message(title))
            continue
        masked_volume, left_texture, right_texture = _project_hemispheres(volume, brain_mask)
        peak = float(np.max(masked_volume)) if masked_volume.size else 0.0
        threshold = 0.15 * peak if peak > 0.0 else None
        _draw_lateral_pair(
            figure,
            cell,
            left_texture,
            right_texture,
            caption,
            threshold=threshold,
            vmin=threshold,
            vmax=peak if peak > 0.0 else None,
            cmap=_INTENSITY_CMAP,
            plotting=plotting,
            colorbar=True,
            caption_fontsize=_LARGE_CAPTION_FONTSIZE,
            bold_caption=title == "Exp2Brain" and _exp2brain_wins_row(dice_scores),
        )
    figure.suptitle(query_text, fontsize=16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


def _draw_dice_overlap(
    entry: ContrastRegistryEntry,
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    target: np.ndarray,
    ibc_map: np.ndarray | None,
    brain_mask: np.ndarray,
    output_path: Path,
) -> None:
    from nilearn import plotting

    curve_rows = _dice_curve_rows(entry, predictions_by_model, target, ibc_map, brain_mask)
    n_columns = max(len(curve_rows), 1)
    n_rows = len(_THRESHOLD_FRACTIONS)
    figure = plt.figure(figsize=(3.4 + 2.45 * n_columns, 0.78 + 1.48 * n_rows))
    figure.suptitle(entry.query_text, y=0.975, fontsize=16)
    outer = figure.add_gridspec(
        1,
        2,
        width_ratios=[1.15, n_columns + 0.38],
        wspace=0.02,
        left=0.047,
        right=0.995,
        top=0.87,
        bottom=0.17,
    )
    curve_axis = figure.add_subplot(outer[0, 0])
    peak_dice = 0.0
    for title, fractions, scores, _volume in curve_rows:
        curve_axis.plot(
            fractions,
            scores,
            color=_CURVE_COLORS.get(title, "#333333"),
            label=title,
            linewidth=2.2,
        )
        if scores.size:
            peak_dice = max(peak_dice, float(np.max(scores)))
    upper = peak_dice * 1.08 if peak_dice > 0.0 else 0.1
    curve_axis.set_xlim(0.05, 0.30)
    curve_axis.set_ylim(-0.05 * upper, upper)
    curve_axis.set_xlabel("Threshold", fontsize=12)
    curve_axis.set_ylabel("Dice", fontsize=12)
    curve_axis.tick_params(labelsize=11)
    curve_axis.legend(fontsize=10, loc="best", frameon=False)
    overlap_grid = outer[0, 1].subgridspec(
        n_rows + 1,
        n_columns + 1,
        width_ratios=[0.38, *([1.0] * n_columns)],
        height_ratios=[0.26, *([1.0] * n_rows)],
        wspace=0.02,
        hspace=0.04,
    )
    curve_columns = [(title, volume) for title, _, _, volume in curve_rows]
    dice_by_fraction = {
        fraction: _dice_scores_for_row(curve_columns, target, brain_mask, fraction)
        for fraction in _THRESHOLD_FRACTIONS
    }
    for column_index, (title, _fractions, _scores, volume) in enumerate(curve_rows):
        _draw_column_header(figure, overlap_grid[0, column_index + 1], title)
        for row_index, fraction in enumerate(_THRESHOLD_FRACTIONS):
            percent = int(round(fraction * 100))
            if column_index == 0:
                _draw_row_label(figure, overlap_grid[row_index + 1, 0], f"{percent}%")
            cell = overlap_grid[row_index + 1, column_index + 1]
            if volume is None:
                _draw_missing_panel(
                    figure,
                    cell,
                    "",
                    "Dice unavailable",
                    caption_fontsize=_LARGE_CAPTION_FONTSIZE,
                    message=_missing_map_message(title),
                )
                continue
            dice_scores = dice_by_fraction[fraction]
            _draw_overlap_cell(
                figure,
                cell,
                volume,
                target,
                brain_mask,
                fraction,
                _dice_caption(dice_scores[title]),
                plotting,
                bold_caption=title == "Exp2Brain" and _exp2brain_wins_row(dice_scores),
            )
    _draw_overlap_legend(figure)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


def _dice_curve_rows(
    entry: ContrastRegistryEntry,
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    target: np.ndarray,
    ibc_map: np.ndarray | None,
    brain_mask: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]]:
    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]] = []
    if ibc_map is not None:
        fractions, scores = dice_at_fractions(ibc_map, target, brain_mask)
        rows.append(("IBC contrast", fractions, scores, ibc_map))
    for model_name, model_maps in predictions_by_model.items():
        if model_name in _BASELINE_MODEL_NAMES:
            continue
        volume = model_maps.get(entry.contrast_id)
        if volume is None:
            continue
        fractions, scores = dice_at_fractions(volume, target, brain_mask)
        rows.append(("Exp2Brain", fractions, scores, volume))
    named = (
        ("text2brain", "Text2Brain"),
        ("neuroquery", "NeuroQuery"),
        ("neurosynth", "Neurosynth"),
    )
    for model_name, title in named:
        volume = predictions_by_model.get(model_name, {}).get(entry.contrast_id)
        if volume is None:
            rows.append((title, DICE_FRACTIONS, np.zeros_like(DICE_FRACTIONS), None))
            continue
        fractions, scores = dice_at_fractions(volume, target, brain_mask)
        rows.append((title, fractions, scores, volume))
    return rows


def _dice_at_fraction(
    prediction: np.ndarray,
    target: np.ndarray,
    brain_mask: np.ndarray,
    fraction: float,
) -> float:
    return dice_coefficient(
        top_k_binary_mask(prediction, brain_mask, fraction),
        top_k_binary_mask(target, brain_mask, fraction),
    )


def _restrict_to_top_k(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """Keep signed intensities inside the top-k set and zero the rest."""
    selected = top_k_binary_mask(volume, brain_mask, fraction)
    restricted = np.zeros(np.asarray(volume).shape, dtype=np.float32)
    restricted[selected] = np.asarray(volume, dtype=np.float32)[selected]
    return restricted


def _missing_map_message(column_title: str) -> str:
    if column_title == "Neurosynth":
        return "no vocabulary hit"
    if column_title == "IBC contrast":
        return "no IBC map"
    return "no map"


def _dice_scores_for_row(
    columns: list[tuple[str, np.ndarray | None]],
    target: np.ndarray,
    brain_mask: np.ndarray,
    fraction: float,
) -> dict[str, float]:
    return {
        title: _dice_at_fraction(volume, target, brain_mask, fraction)
        for title, volume in columns
        if volume is not None and title != "HCP target"
    }


def _exp2brain_wins_row(scores: dict[str, float]) -> bool:
    """Compare unrounded scores of the displayed predictions. IBC is a reference."""
    baselines = [value for title, value in scores.items() if title not in ("Exp2Brain", "IBC contrast")]
    ours = scores.get("Exp2Brain")
    return ours is not None and bool(baselines) and ours > max(baselines)


def _dice_caption(score: float | None) -> str:
    return "Dice unavailable" if score is None else f"Dice = {score:.3f}"


def _draw_overlap_legend(figure) -> None:
    target, prediction, overlap = _OVERLAP_COLORS
    figure.legend(
        handles=[
            Patch(facecolor=target, edgecolor="0.25", label="Target only"),
            Patch(facecolor=overlap, edgecolor="0.25", label="Overlap"),
            Patch(facecolor=prediction, edgecolor="0.25", label="Prediction only"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        fontsize=_LARGE_CAPTION_FONTSIZE,
        handlelength=1.0,
    )


def _draw_overlap_cell(
    figure,
    cell,
    volume: np.ndarray,
    target: np.ndarray,
    brain_mask: np.ndarray,
    fraction: float,
    caption: str,
    plotting,
    *,
    bold_caption: bool,
) -> None:
    labels = overlap_label_volume(volume, target, brain_mask, fraction)
    _, left_texture, right_texture = _project_hemispheres(
        labels, brain_mask, interpolation="nearest_most_frequent"
    )
    _draw_lateral_pair(
        figure,
        cell,
        np.rint(left_texture),
        np.rint(right_texture),
        caption,
        threshold=0.5,
        vmin=1,
        vmax=3,
        cmap=_OVERLAP_CMAP,
        plotting=plotting,
        colorbar=False,
        roi=True,
        caption_fontsize=_LARGE_CAPTION_FONTSIZE,
        bold_caption=bold_caption,
    )


def _draw_continuous_top_k_cell(
    figure,
    cell,
    volume: np.ndarray | None,
    brain_mask: np.ndarray,
    fraction: float,
    caption: str,
    plotting,
    *,
    missing_message: str,
    bold_caption: bool,
) -> None:
    if volume is None:
        _draw_missing_panel(
            figure,
            cell,
            "",
            caption,
            caption_fontsize=_LARGE_CAPTION_FONTSIZE,
            message=missing_message,
        )
        return
    restricted = _restrict_to_top_k(volume, brain_mask, fraction)
    masked_volume, left_texture, right_texture = _project_hemispheres(restricted, brain_mask)
    peak = float(np.max(masked_volume)) if masked_volume.size else 0.0
    # Hide interpolation tails below 15% of the peak, same display rule as the
    # single-row surface montage. The Dice caption still uses the full top-k set.
    threshold = 0.15 * peak if peak > 0.0 else None
    _draw_lateral_pair(
        figure,
        cell,
        left_texture,
        right_texture,
        caption,
        threshold=threshold,
        vmin=threshold,
        vmax=peak if peak > 0.0 else None,
        cmap=_INTENSITY_CMAP,
        plotting=plotting,
        colorbar=True,
        caption_fontsize=_LARGE_CAPTION_FONTSIZE,
        bold_caption=bold_caption,
    )


def _draw_threshold_row(
    figure, cells, columns, target, brain_mask, fraction, plotting, *, show_overlap: bool = False
) -> None:
    dice_scores = _dice_scores_for_row(
        [(title, volume) for title, volume, _ in columns], target, brain_mask, fraction
    )
    exp2brain_wins = _exp2brain_wins_row(dice_scores)
    for cell, (title, volume, show_dice) in zip(cells, columns):
        bold_caption = title == "Exp2Brain" and exp2brain_wins
        caption = _dice_caption(dice_scores.get(title)) if show_dice else f"{fraction:.0%}"
        if show_overlap:
            pair = cell.subgridspec(2, 1, height_ratios=[1.08, 1.0], hspace=0.02)
            cell = pair[0, 0]
            if show_dice and volume is not None:
                _draw_overlap_cell(
                    figure, pair[1, 0], volume, target, brain_mask, fraction, caption, plotting,
                    bold_caption=bold_caption,
                )
                caption = ""
        _draw_continuous_top_k_cell(
            figure, cell, volume, brain_mask, fraction, caption, plotting,
            missing_message=_missing_map_message(title),
            bold_caption=bold_caption,
        )


def _draw_threshold_montage(
    query_text: str,
    columns: list[tuple[str, np.ndarray | None, bool]],
    target: np.ndarray,
    brain_mask: np.ndarray,
    output_path: Path,
) -> None:
    from nilearn import plotting

    n_columns = max(len(columns), 1)
    n_rows = len(_THRESHOLD_FRACTIONS)
    figure = plt.figure(figsize=(2.45 * n_columns, 0.42 + 1.84 * n_rows))
    grid = figure.add_gridspec(
        n_rows + 1,
        n_columns,
        height_ratios=[0.26, *([1.0] * n_rows)],
        wspace=0.01,
        hspace=0.02,
        left=0.005,
        right=0.995,
        top=0.90,
        bottom=0.02,
    )
    for column_index, (title, _volume, _show_dice) in enumerate(columns):
        _draw_column_header(figure, grid[0, column_index], title)
    for row_index, fraction in enumerate(_THRESHOLD_FRACTIONS):
        cells = [grid[row_index + 1, i] for i in range(n_columns)]
        _draw_threshold_row(figure, cells, columns, target, brain_mask, fraction, plotting)
    figure.suptitle(query_text, fontsize=16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


def _draw_contrast_summary(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    brain_mask: np.ndarray,
    fraction: float,
    output_path: Path,
) -> None:
    from nilearn import plotting

    column_sets = [
        _comparison_columns(entry, predictions_by_model, targets, ibc_maps) for entry in entries
    ]
    n_columns = max(len(columns) for columns in column_sets)
    n_rows = len(entries)
    figure = plt.figure(figsize=(2.45 * n_columns + 2.6, 1.0 + 3.35 * n_rows))
    grid = figure.add_gridspec(
        n_rows + 1,
        n_columns + 1,
        width_ratios=[1.2, *([1.0] * n_columns)],
        height_ratios=[0.13, *([1.0] * n_rows)],
        wspace=0.01,
        hspace=0.06,
        left=0.005,
        right=0.995,
        top=0.93,
        bottom=0.062,
    )
    percent = int(round(fraction * 100))
    header_columns = max(column_sets, key=len)
    for column_index, (title, _volume, _show_dice) in enumerate(header_columns):
        _draw_column_header(figure, grid[0, column_index + 1], title)
    for row_index, (entry, columns) in enumerate(zip(entries, column_sets)):
        label_axis = figure.add_subplot(grid[row_index + 1, 0])
        label_axis.axis("off")
        label_axis.text(
            0.98,
            0.74,
            "\n".join(textwrap.wrap(entry.query_text, width=22)),
            ha="right",
            va="center",
            fontsize=15,
        )
        target = targets[entry.contrast_id]
        cells = [grid[row_index + 1, i + 1] for i in range(len(columns))]
        _draw_threshold_row(
            figure, cells, columns, target, brain_mask, fraction, plotting, show_overlap=True
        )
    figure.suptitle(f"Dice at the top {percent}%", y=0.975, fontsize=16)
    _draw_overlap_legend(figure)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


def _fsaverage_meshes():
    """Load fsaverage5 meshes once per process."""
    global _FSAVERAGE_MESHES
    if _FSAVERAGE_MESHES is None:
        from nilearn.datasets import fetch_surf_fsaverage

        _FSAVERAGE_MESHES = fetch_surf_fsaverage(mesh="fsaverage5")
    return _FSAVERAGE_MESHES


def _project_hemispheres(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    interpolation: str = "linear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask a volume and sample it onto both fsaverage5 hemispheres.

    Args:
        volume (np.ndarray): Cropped map.
        brain_mask (np.ndarray): Shared brain mask.
        interpolation (str): ``linear`` for continuous maps, nearest for labels.

    Returns:
        tuple: Masked volume, left texture, and right texture.
    """
    from nilearn import surface

    masked_volume = np.asarray(volume, dtype=np.float32) * brain_mask
    image = array_to_cropped_nifti(masked_volume)
    meshes = _fsaverage_meshes()
    left_texture = surface.vol_to_surf(
        image,
        meshes["pial_left"],
        inner_mesh=meshes["white_left"],
        interpolation=interpolation,
    )
    right_texture = surface.vol_to_surf(
        image,
        meshes["pial_right"],
        inner_mesh=meshes["white_right"],
        interpolation=interpolation,
    )
    return masked_volume, np.asarray(left_texture), np.asarray(right_texture)


def _draw_row_label(figure, cell, label: str) -> None:
    axis = figure.add_subplot(cell)
    axis.axis("off")
    axis.text(
        1.0,
        0.62,
        label,
        ha="right",
        va="center",
        fontsize=_LARGE_CAPTION_FONTSIZE,
    )


def _draw_column_header(figure, cell, title: str) -> None:
    axis = figure.add_subplot(cell)
    axis.axis("off")
    if title:
        axis.text(
            0.5,
            0.0,
            title,
            ha="center",
            va="bottom",
            fontsize=_LARGE_TITLE_FONTSIZE,
        )


def _zoom_brain(axis) -> None:
    """Pull the camera in so the hemisphere fills the axes."""
    axis.set_box_aspect(None, zoom=_BRAIN_ZOOM)


def _draw_lateral_pair(
    figure,
    cell,
    left_texture: np.ndarray,
    right_texture: np.ndarray,
    caption: str,
    threshold,
    vmin,
    vmax,
    cmap,
    plotting,
    colorbar: bool,
    roi: bool = False,
    caption_fontsize: float = 16,
    bold_caption: bool = False,
) -> None:
    meshes = _fsaverage_meshes()
    show_scale = colorbar and vmin is not None and vmax is not None and vmax > vmin
    ratios = [1.0, 0.17, 0.27] if colorbar else [1.0, 0.34]
    inner = cell.subgridspec(len(ratios), 2, height_ratios=ratios, wspace=0.0, hspace=0.0)
    left_axis = figure.add_subplot(inner[0, 0], projection="3d")
    right_axis = figure.add_subplot(inner[0, 1], projection="3d")
    if show_scale:
        scale_axis = figure.add_subplot(inner[1, :])
        scale_axis.axis("off")
        color_axis = scale_axis.inset_axes([0.34, 0.83, 0.32, 0.32])
        mapping = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        scale = figure.colorbar(mapping, cax=color_axis, orientation="horizontal")
        scale.set_ticks([])
        scale.outline.set_linewidth(0.6)
        scale_axis.text(0.31, 0.99, f"{vmin:.3g}", ha="right", va="center", fontsize=10)
        scale_axis.text(0.69, 0.99, f"{vmax:.3g}", ha="left", va="center", fontsize=10)
    caption_axis = figure.add_subplot(inner[-1, :])
    caption_axis.axis("off")
    if caption:
        caption_axis.text(
            0.5,
            1.0,
            caption,
            ha="center",
            va="top",
            fontsize=caption_fontsize,
            fontweight="bold" if bold_caption else "normal",
        )
    plot = plotting.plot_surf_roi if roi else plotting.plot_surf_stat_map
    shared = {
        "bg_on_data": True,
        "engine": "matplotlib",
        "cmap": cmap,
        "threshold": threshold,
        "vmin": vmin,
        "vmax": vmax,
        "colorbar": False,
        "figure": figure,
    }
    plot(
        meshes["infl_left"],
        left_texture,
        hemi="left",
        view="lateral",
        bg_map=meshes["sulc_left"],
        axes=left_axis,
        **shared,
    )
    plot(
        meshes["infl_right"],
        right_texture,
        hemi="right",
        view="lateral",
        bg_map=meshes["sulc_right"],
        axes=right_axis,
        **shared,
    )
    _zoom_brain(left_axis)
    _zoom_brain(right_axis)


def _draw_missing_panel(
    figure,
    cell,
    title: str,
    caption: str,
    title_fontsize: float = 8,
    caption_fontsize: float = 8,
    message: str = "no vocabulary hit",
) -> None:
    axis = figure.add_subplot(cell)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_frame_on(False)
    if title:
        axis.text(0.5, 0.72, title, ha="center", va="center", fontsize=title_fontsize)
    axis.text(0.5, 0.48, message, ha="center", va="center", fontsize=caption_fontsize)
    if caption:
        axis.text(
            0.5,
            0.08,
            caption,
            ha="center",
            va="bottom",
            fontsize=caption_fontsize,
        )
