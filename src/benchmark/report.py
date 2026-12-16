"""Write external-benchmark tables and figures."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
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
    "ngohgia_text2brain",
    "official_text2brain",
    "neuroquery",
    "neurosynth",
    "mean_train_map",
}
_CURVE_COLORS = {
    "IBC contrast": "#9e9e9e",
    "Our model": "#5c6bc0",
    "ngohgia Text2Brain": "#c2185b",
    "NeuroQuery": "#f4c430",
    "Neurosynth": "#e67e22",
}
_OVERLAP_CMAP = ListedColormap(["#2166ac", "#d73027", "#fee08b"])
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


def plot_reliable_dice(
    scores: list[PerContrastScore],
    reliability: list[ReliabilityRow],
    output_path: Path,
) -> None:
    """Bar chart of Dice AUC on the reliable contrasts, sorted by IBC–HCP agreement.

    Args:
        scores (list[PerContrastScore]): Per-contrast scores.
        reliability (list[ReliabilityRow]): Reliability rows.
        output_path (Path): PNG destination.
    """
    reliable = [row for row in reliability if row.reliable]
    reliable.sort(key=lambda row: row.dice_auc, reverse=True)
    if not reliable:
        return
    contrast_ids = [row.contrast_id for row in reliable]
    labels = [row.query_text for row in reliable]
    model_names = list(dict.fromkeys(score.model for score in scores))
    lookup = {(score.model, score.contrast_id): score.dice_auc for score in scores}
    positions = np.arange(len(contrast_ids))
    width = 0.8 / max(len(model_names), 1)
    figure, axis = plt.subplots(figsize=(max(12, len(contrast_ids) * 0.45), 6))
    for model_index, model_name in enumerate(model_names):
        heights = [lookup.get((model_name, contrast_id), 0.0) for contrast_id in contrast_ids]
        axis.bar(positions + model_index * width, heights, width=width, label=model_name)
    axis.set_xticks(positions + width * (len(model_names) - 1) / 2)
    axis.set_xticklabels(labels, rotation=70, ha="right", fontsize=8)
    axis.set_ylabel("Dice AUC")
    axis.set_title("Dice AUC on above-mean IBC–HCP contrasts")
    axis.legend(fontsize=8)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_qualitative_glass_brains(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
) -> None:
    """Save glass-brain views for the Fig. 4 example contrasts.

    Voxels outside ``brain_mask`` are set to zero before plotting so background
    amplitudes do not dominate the glass brain. A display threshold of 15% of
    the remaining maximum hides near-zero in-brain noise.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        output_dir (Path): Directory that will contain ``qualitative/``.
        brain_mask (np.ndarray): Shared brain mask, same shape as each volume.
    """
    from nilearn import plotting

    from src.training.utilities import zero_outside_brain_for_plot

    examples = [entry for entry in entries if entry.paper_in_fig4]
    for entry in examples:
        if entry.contrast_id not in targets:
            continue
        contrast_dir = output_dir / "qualitative" / entry.contrast_id.lower()
        contrast_dir.mkdir(parents=True, exist_ok=True)
        panels: list[tuple[str, np.ndarray]] = [("hcp_target", targets[entry.contrast_id])]
        for model_name, model_maps in predictions_by_model.items():
            if entry.contrast_id in model_maps:
                panels.append((model_name, model_maps[entry.contrast_id]))
        for panel_name, volume in panels:
            masked_volume = zero_outside_brain_for_plot(volume, brain_mask)
            peak = float(np.max(masked_volume)) if masked_volume.size else 0.0
            threshold = 0.15 * peak if peak > 0.0 else 0.0
            safe_name = panel_name.replace("/", "_")
            display = plotting.plot_glass_brain(
                array_to_cropped_nifti(masked_volume),
                display_mode="lyrz",
                colorbar=True,
                threshold=threshold,
                title=f"{entry.query_text} | {panel_name}",
                output_file=str(contrast_dir / f"{safe_name}.png"),
            )
            if display is not None:
                display.close()


def plot_fig4_surface_montages(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
) -> None:
    """Save a Fig. 4 style lateral surface montage for each example contrast.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        ibc_maps (dict[str, np.ndarray]): IBC group maps.
        output_dir (Path): Directory that will contain ``qualitative/``.
        brain_mask (np.ndarray): Shared brain mask.
    """
    for entry in entries:
        if not entry.paper_in_fig4 or entry.contrast_id not in targets:
            continue
        columns = _fig4_columns(entry, predictions_by_model, targets, ibc_maps)
        contrast_dir = output_dir / "qualitative" / entry.contrast_id.lower()
        contrast_dir.mkdir(parents=True, exist_ok=True)
        _draw_fig4_montage(
            entry.query_text,
            columns,
            targets[entry.contrast_id],
            brain_mask,
            contrast_dir / "fig4_surface_montage.png",
        )


def plot_fig_s1_dice_overlaps(
    entries: list[ContrastRegistryEntry],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
) -> None:
    """Save a Fig. S1 style Dice curve and overlap montage for each example.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        predictions_by_model: Successful maps by model and contrast id.
        targets (dict[str, np.ndarray]): HCP maps.
        ibc_maps (dict[str, np.ndarray]): IBC group maps.
        output_dir (Path): Directory that will contain ``qualitative/``.
        brain_mask (np.ndarray): Shared brain mask.
    """
    for entry in entries:
        if not entry.paper_in_fig4 or entry.contrast_id not in targets:
            continue
        contrast_dir = output_dir / "qualitative" / entry.contrast_id.lower()
        contrast_dir.mkdir(parents=True, exist_ok=True)
        _draw_fig_s1(
            entry,
            predictions_by_model,
            targets[entry.contrast_id],
            ibc_maps.get(entry.contrast_id),
            brain_mask,
            contrast_dir / "fig_s1_dice_overlap.png",
        )


def _fig4_columns(
    entry: ContrastRegistryEntry,
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
) -> list[tuple[str, np.ndarray | None]]:
    columns: list[tuple[str, np.ndarray | None]] = [
        ("HCP target", targets[entry.contrast_id])
    ]
    if entry.contrast_id in ibc_maps:
        columns.append(("IBC contrast", ibc_maps[entry.contrast_id]))
    for model_name, model_maps in predictions_by_model.items():
        if model_name in _BASELINE_MODEL_NAMES:
            continue
        volume = model_maps.get(entry.contrast_id)
        if volume is not None:
            columns.append(("Our model", volume))
    named_baselines = (
        ("ngohgia_text2brain", "ngohgia Text2Brain"),
        ("neurosynth", "Neurosynth"),
        ("neuroquery", "NeuroQuery"),
    )
    for model_name, title in named_baselines:
        volume = predictions_by_model.get(model_name, {}).get(entry.contrast_id)
        if model_name == "neurosynth" or volume is not None:
            columns.append((title, volume))
    return columns


def _draw_fig4_montage(
    query_text: str,
    columns: list[tuple[str, np.ndarray | None]],
    target: np.ndarray,
    brain_mask: np.ndarray,
    output_path: Path,
) -> None:
    from nilearn import plotting

    figure = plt.figure(figsize=(2.6 * max(len(columns), 1), 4.6))
    grid = figure.add_gridspec(1, len(columns), wspace=0.35, left=0.02, right=0.98, top=0.82, bottom=0.08)
    for column_index, (title, volume) in enumerate(columns):
        cell = grid[0, column_index]
        caption = ""
        if title != "HCP target":
            if volume is None:
                caption = "Dice = 0.000"
            else:
                caption = f"Dice = {_dice_at_fraction(volume, target, brain_mask, 0.10):.3f}"
        if volume is None:
            _draw_missing_panel(figure, cell, title, caption)
            continue
        masked_volume, left_texture, right_texture = _project_hemispheres(volume, brain_mask)
        peak = float(np.max(masked_volume)) if masked_volume.size else 0.0
        threshold = 0.15 * peak if peak > 0.0 else None
        _draw_lateral_pair(
            figure,
            cell,
            left_texture,
            right_texture,
            title,
            caption,
            threshold=threshold,
            vmin=threshold,
            vmax=peak if peak > 0.0 else None,
            cmap="hot",
            plotting=plotting,
            colorbar=True,
        )
    figure.suptitle(query_text, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


def _draw_fig_s1(
    entry: ContrastRegistryEntry,
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    target: np.ndarray,
    ibc_map: np.ndarray | None,
    brain_mask: np.ndarray,
    output_path: Path,
) -> None:
    from nilearn import plotting

    curve_rows = _s1_curve_rows(entry, predictions_by_model, target, ibc_map, brain_mask)
    overlap_rows = [row for row in curve_rows if row[3] is not None and row[0] != "Neurosynth"]
    if any(row[0] == "Neurosynth" and row[3] is not None for row in curve_rows):
        overlap_rows.extend(row for row in curve_rows if row[0] == "Neurosynth")
    figure = plt.figure(figsize=(16, 2.8 * max(len(overlap_rows), 1) + 1.2))
    outer = figure.add_gridspec(1, 2, width_ratios=[1.05, 2.6], wspace=0.18, left=0.05, right=0.98, top=0.88, bottom=0.08)
    curve_axis = figure.add_subplot(outer[0, 0])
    for title, fractions, scores, _volume in curve_rows:
        curve_axis.plot(fractions, scores, color=_CURVE_COLORS.get(title, "#333333"), label=title, linewidth=2)
    curve_axis.set_xlim(0.05, 0.30)
    curve_axis.set_ylim(0.0, 1.0)
    curve_axis.set_xlabel("Threshold")
    curve_axis.set_ylabel("Dice")
    curve_axis.set_title(entry.query_text, fontsize=10)
    curve_axis.legend(fontsize=8, loc="best")
    overlap_grid = outer[0, 1].subgridspec(max(len(overlap_rows), 1), 3, wspace=0.25, hspace=0.45)
    fractions_to_show = (0.10, 0.20, 0.30)
    for row_index, (title, _fractions, _scores, volume) in enumerate(overlap_rows):
        for column_index, fraction in enumerate(fractions_to_show):
            labels = overlap_label_volume(volume, target, brain_mask, fraction)
            _masked, left_texture, right_texture = _project_hemispheres(
                labels, brain_mask, interpolation="nearest_most_frequent"
            )
            dice = _dice_at_fraction(volume, target, brain_mask, fraction)
            _draw_lateral_pair(
                figure,
                overlap_grid[row_index, column_index],
                np.rint(left_texture),
                np.rint(right_texture),
                title if column_index == 0 else "",
                f"{int(fraction * 100)}%  Dice = {dice:.3f}",
                threshold=0.5,
                vmin=1,
                vmax=3,
                cmap=_OVERLAP_CMAP,
                plotting=plotting,
                colorbar=False,
                roi=True,
            )
    figure.suptitle(f"{entry.query_text} overlap", fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


def _s1_curve_rows(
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
        rows.append(("Our model", fractions, scores, volume))
    named = (
        ("ngohgia_text2brain", "ngohgia Text2Brain"),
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

    from src.training.utilities import zero_outside_brain_for_plot

    masked_volume = zero_outside_brain_for_plot(volume, brain_mask)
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


def _draw_lateral_pair(
    figure,
    cell,
    left_texture: np.ndarray,
    right_texture: np.ndarray,
    title: str,
    caption: str,
    threshold,
    vmin,
    vmax,
    cmap,
    plotting,
    colorbar: bool,
    roi: bool = False,
) -> None:
    meshes = _fsaverage_meshes()
    inner = cell.subgridspec(1, 2, wspace=0.02)
    left_axis = figure.add_subplot(inner[0, 0], projection="3d")
    right_axis = figure.add_subplot(inner[0, 1], projection="3d")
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
        colorbar=colorbar,
        **{key: value for key, value in shared.items() if key != "colorbar"},
    )
    left_box = left_axis.get_position()
    right_box = right_axis.get_position()
    center = (left_box.x0 + right_box.x1) / 2.0
    figure.text(center, left_box.y1 + 0.015, title, ha="center", va="bottom", fontsize=8)
    if caption:
        figure.text(center, left_box.y0 - 0.02, caption, ha="center", va="top", fontsize=8)


def _draw_missing_panel(figure, cell, title: str, caption: str) -> None:
    axis = figure.add_subplot(cell)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_frame_on(False)
    axis.text(0.5, 0.62, title, ha="center", va="center", fontsize=8)
    axis.text(0.5, 0.45, "no vocabulary hit", ha="center", va="center", fontsize=8)
    if caption:
        axis.text(0.5, 0.28, caption, ha="center", va="center", fontsize=8)
