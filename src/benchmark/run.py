"""Run the external HCP/IBC text-to-brain benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import traceback
from pathlib import Path

import numpy as np

from src.benchmark.io import load_contrast_registry, load_hcp_maps, load_ibc_group_maps
from src.dataset_paths import resolve_processed_path
from src.benchmark.metrics import dice_auc, masked_pearson
from src.benchmark.predictors import (
    MeanTrainingMapPredictor,
    NeuroQueryPredictor,
    NeurosynthPredictor,
    OfficialText2BrainPredictor,
    OurModelPredictor,
    training_map_paths,
)
from src.benchmark.reliability import reliability_rows
from src.benchmark.report import (
    paired_tests,
    plot_contrast_threshold_summaries,
    plot_dice_auc_distribution,
    plot_dice_overlaps,
    plot_reliable_dice,
    plot_surface_montages,
    plot_threshold_montages,
    write_score_tables,
    write_summary,
)
from src.benchmark.schemas import BenchmarkConfig, PerContrastScore
from src.benchmark.space import cropped_reference_image, load_brain_mask, save_cropped_nifti

logger = logging.getLogger(__name__)

DEFAULT_OUR_RUN = (
    "outputs/text2brain/"
    "full_none_unfreeze2_pooler_brain_masked_peak_weighted_mse_corr_paraphrase_v1/seed42"
)
_KNOWN_MODEL_NAMES = {
    "exp2brain",
    "text2brain",
    "neuroquery",
    "neurosynth",
    "mean_train_map",
}
_TEXT2BRAIN_ALIASES = {"official_text2brain", "ngohgia_text2brain"}
_COMPARISON_MODELS = ("text2brain", "neuroquery", "neurosynth", "mean_train_map")
_QUALITATIVE_SAMPLE_SEED = 0
_GLASS_PNG_NAMES = {
    "exp2brain.png",
    "text2brain.png",
    "hcp_target.png",
    "neuroquery.png",
    "neurosynth.png",
    "mean_train_map.png",
    "ngohgia_text2brain.png",
    "official_text2brain.png",
}
NGOHGIA_CHECKPOINT = "outputs/external_benchmark/_cache/ngohgia_text2brain/text2brain.safetensors"


def canonical_model_name(model_name: str) -> str:
    """Map legacy folder names onto exp2brain and text2brain.

    Args:
        model_name (str): Model folder or score-table name.

    Returns:
        str: Canonical name used in new reports.
    """
    if model_name in _TEXT2BRAIN_ALIASES:
        return "text2brain"
    if model_name in _KNOWN_MODEL_NAMES:
        return model_name
    return "exp2brain"


def experiment_name(run: str | Path) -> str:
    """Return the experiment directory name for a checkpoint run.

    Args:
        run (str | Path): Run directory, or a ``seed*`` directory inside it.

    Returns:
        str: Folder name used under ``outputs/external_benchmark``.
    """
    path = Path(run)
    if path.name.startswith("seed"):
        return path.parent.name
    return path.name


def output_dir_for_run(run: str | Path, repo_root: Path) -> Path:
    """Build the benchmark directory for one checkpoint.

    Args:
        run (str | Path): Checkpoint run passed as ``--our-run``.
        repo_root (Path): Repository root.

    Returns:
        Path: ``outputs/external_benchmark/<experiment>/<seed>``.
    """
    path = Path(run)
    seed_name = path.name if path.name.startswith("seed") else "seed42"
    return repo_root / "outputs" / "external_benchmark" / experiment_name(run) / seed_name


def dataset_files_for_run(run: str | Path, repo_root: Path) -> tuple[str, str]:
    """Read the brain mask and training-map glob recorded for a checkpoint.

    Args:
        run (str | Path): Run directory that may contain ``train_config.json``.
        repo_root (Path): Repository root.

    Returns:
        tuple[str, str]: Brain-mask path and training-map glob, relative to the repo.
    """
    from src.training.config import load_train_config

    run_dir = Path(run)
    if not run_dir.is_absolute():
        run_dir = repo_root / run_dir
    config_path = run_dir / "train_config.json"
    if not config_path.is_file():
        return (
            "data/v4_short_query/processed/activation_maps/brain_mask.npy",
            "data/v4_short_query/processed/activation_maps/**/*.npy",
        )
    config = load_train_config(config_path)
    maps_root = Path(config.activation_maps_root)
    return config.brain_mask_path, str(maps_root / "**/*.npy")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        default="data/external/benchmark/hcp_ibc_contrast_registry.json",
    )
    parser.add_argument("--our-run", action="append", default=[])
    parser.add_argument("--our-checkpoint", default="best-corr")
    parser.add_argument(
        "--baselines",
        default="text2brain,neuroquery,neurosynth,mean_train_map",
    )
    parser.add_argument(
        "--train-maps-glob",
        default=None,
    )
    parser.add_argument(
        "--official-checkpoint",
        default=NGOHGIA_CHECKPOINT,
    )
    parser.add_argument("--official-bert-dir", default="allenai/scibert_scivocab_uncased")
    parser.add_argument("--neuroquery-data-dir", default=None)
    parser.add_argument("--neurosynth-data-dir", default="data/external/neurosynth_cache")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--qualitative-only",
        action="store_true",
        help="Redraw qualitative figures from saved predictions.",
    )
    parser.add_argument(
        "--neurosynth-only",
        action="store_true",
        help="Recompute Neurosynth predictions and scores without rerunning other models.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    our_runs = args.our_run or [DEFAULT_OUR_RUN]
    if len(our_runs) != 1:
        raise SystemExit("Pass exactly one --our-run. Each checkpoint gets its own output folder.")
    repo_root = Path(args.repo_root).resolve()
    baselines = [name.strip() for name in args.baselines.split(",") if name.strip()]
    brain_mask_path, train_maps_glob = dataset_files_for_run(our_runs[0], repo_root)
    if args.train_maps_glob:
        train_maps_glob = args.train_maps_glob
    return BenchmarkConfig(
        registry_path=args.registry,
        our_runs=our_runs,
        our_checkpoint=args.our_checkpoint,
        baselines=baselines,
        train_maps_glob=train_maps_glob,
        brain_mask_path=brain_mask_path,
        output_dir=str(output_dir_for_run(our_runs[0], repo_root)),
        official_checkpoint=args.official_checkpoint,
        official_bert_dir=args.official_bert_dir,
        neuroquery_data_dir=args.neuroquery_data_dir,
        neurosynth_data_dir=args.neurosynth_data_dir,
        repo_root=args.repo_root,
    )


def _score_volumes(
    model_name: str,
    queries: list[tuple[str, str]],
    volumes: list[np.ndarray | None],
    failures: list[str],
    targets: dict[str, np.ndarray],
    brain_mask: np.ndarray,
    prediction_dir: Path,
) -> tuple[list[PerContrastScore], dict[str, np.ndarray]]:
    scores: list[PerContrastScore] = []
    kept: dict[str, np.ndarray] = {}
    for (contrast_id, query_text), volume, failure in zip(queries, volumes, failures, strict=True):
        if volume is None:
            scores.append(
                PerContrastScore(
                    contrast_id=contrast_id,
                    query_text=query_text,
                    model=model_name,
                    dice_auc=0.0,
                    pearson_r=None,
                    failed=True,
                    failure_reason=failure,
                )
            )
            continue
        target = targets[contrast_id]
        scores.append(
            PerContrastScore(
                contrast_id=contrast_id,
                query_text=query_text,
                model=model_name,
                dice_auc=dice_auc(volume, target, brain_mask),
                pearson_r=masked_pearson(volume, target, brain_mask),
                failed=False,
            )
        )
        kept[contrast_id] = volume
        save_cropped_nifti(volume, prediction_dir / model_name / f"{contrast_id}.nii.gz")
    return scores, kept


def _predict_batch(predictor, queries: list[str]) -> tuple[list[np.ndarray | None], list[str]]:
    if hasattr(predictor, "predict_one"):
        volumes: list[np.ndarray | None] = []
        failures: list[str] = []
        for query in queries:
            try:
                volumes.append(predictor.predict_one(query))
                failures.append("")
            except KeyError as error:
                volumes.append(None)
                failures.append(str(error))
        return volumes, failures
    predicted = predictor.predict(queries)
    return list(predicted), [""] * len(queries)


def ensure_official_checkpoint(checkpoint_path: Path) -> None:
    """Download the mirrored Text2Brain weights when they are not on disk.

    Args:
        checkpoint_path (Path): Expected ``.safetensors`` or ``.pth`` path.
    """
    if checkpoint_path.is_file():
        return
    legacy_checkpoint = checkpoint_path.parent.parent / "official_text2brain" / checkpoint_path.name
    if legacy_checkpoint.is_file():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.symlink_to(legacy_checkpoint.resolve())
        return
    from huggingface_hub import hf_hub_download

    filename = "text2brain.safetensors"
    downloaded = Path(
        hf_hub_download(repo_id="neurovlm/text2brain-mirror", filename=filename)
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint_path.suffix == ".safetensors":
        if checkpoint_path.exists() or checkpoint_path.is_symlink():
            checkpoint_path.unlink()
        checkpoint_path.symlink_to(downloaded)
        return
    raise FileNotFoundError(
        f"Official checkpoint {checkpoint_path} is missing. "
        f"A safetensors copy is available at {downloaded}."
    )


def build_predictors(config: BenchmarkConfig, repo_root: Path, reference_image) -> list:
    """Construct every requested predictor, skipping those that cannot load.

    Args:
        config (BenchmarkConfig): Benchmark settings.
        repo_root (Path): Repository root.
        reference_image: Cropped-grid reference used by NeuroQuery resampling.

    Returns:
        list: Predictor objects with ``name`` and ``predict`` or ``predict_one``.
    """
    predictors = []
    for run in config.our_runs:
        run_dir = Path(run) if Path(run).is_absolute() else repo_root / run
        try:
            predictors.append(
                OurModelPredictor(run_dir, config.our_checkpoint, repo_root)
            )
        except Exception:
            logger.exception("Could not load our model at %s", run_dir)
    for baseline in config.baselines:
        try:
            if baseline == "mean_train_map":
                paths = training_map_paths(config.train_maps_glob, repo_root)
                predictors.append(MeanTrainingMapPredictor(paths))
            elif baseline in {"text2brain", "official_text2brain", "ngohgia_text2brain"}:
                checkpoint = Path(config.official_checkpoint)
                if not checkpoint.is_absolute():
                    checkpoint = repo_root / checkpoint
                ensure_official_checkpoint(checkpoint)
                predictors.append(
                    OfficialText2BrainPredictor(checkpoint, config.official_bert_dir)
                )
            elif baseline == "neuroquery":
                data_dir = None
                if config.neuroquery_data_dir:
                    data_dir = Path(config.neuroquery_data_dir)
                    if not data_dir.is_absolute():
                        data_dir = repo_root / data_dir
                predictors.append(NeuroQueryPredictor(data_dir, reference_image))
            elif baseline == "neurosynth":
                data_dir = Path(config.neurosynth_data_dir)
                if not data_dir.is_absolute():
                    data_dir = repo_root / data_dir
                predictors.append(NeurosynthPredictor(data_dir))
            else:
                raise ValueError(f"Unknown baseline: {baseline}")
        except Exception:
            logger.exception("Could not initialize baseline %s", baseline)
            predictors.append(_FailedPredictor(canonical_model_name(baseline), traceback.format_exc()))
    return predictors


class _FailedPredictor:
    """Stand-in that records a loader failure for every contrast."""

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason.splitlines()[-1] if reason else "failed to initialize"

    def predict(self, queries: list[str]) -> list[None]:
        return [None for _ in queries]

    def failure_reason(self) -> str:
        return self.reason


def run_benchmark(config: BenchmarkConfig) -> dict:
    """Score every predictor against HCP targets and write the report.

    Args:
        config (BenchmarkConfig): Benchmark settings.

    Returns:
        dict: Summary payload written to ``summary.json``.
    """
    repo_root = Path(config.repo_root).resolve()
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    registry_path = Path(config.registry_path)
    if not registry_path.is_absolute():
        registry_path = repo_root / registry_path
    entries = load_contrast_registry(registry_path)
    brain_mask = load_brain_mask(resolve_processed_path(repo_root, config.brain_mask_path))
    reference_image = cropped_reference_image()
    logger.info("Resampling %s HCP maps", len(entries))
    targets = load_hcp_maps(entries, repo_root, reference_image)
    logger.info("Building IBC group maps")
    ibc_maps = load_ibc_group_maps(
        entries,
        repo_root,
        output_dir.parent / "_cache" / "ibc_group",
        reference_image,
    )
    reliability = reliability_rows(entries, ibc_maps, targets, brain_mask)
    predictors = build_predictors(config, repo_root, reference_image)
    if not predictors:
        raise RuntimeError("No predictors were loaded")
    query_rows = [(entry.contrast_id, entry.query_text) for entry in entries]
    queries = [query_text for _, query_text in query_rows]
    scores: list[PerContrastScore] = []
    predictions_by_model: dict[str, dict[str, np.ndarray]] = {}
    for predictor in predictors:
        logger.info("Predicting with %s", predictor.name)
        if isinstance(predictor, _FailedPredictor):
            volumes = predictor.predict(queries)
            failures = [predictor.failure_reason() for _ in queries]
        else:
            try:
                volumes, failures = _predict_batch(predictor, queries)
            except Exception:
                logger.exception("Prediction failed for %s", predictor.name)
                reason = traceback.format_exc().splitlines()[-1]
                volumes = [None for _ in queries]
                failures = [reason for _ in queries]
        model_scores, kept = _score_volumes(
            predictor.name,
            query_rows,
            volumes,
            failures,
            targets,
            brain_mask,
            output_dir / "predictions",
        )
        scores.extend(model_scores)
        predictions_by_model[predictor.name] = kept
    write_score_tables(scores, reliability, output_dir)
    reference_model = predictors[0].name
    summary = write_summary(
        scores,
        reliability,
        predictions_by_model,
        targets,
        brain_mask,
        reference_model,
        output_dir,
    )
    plot_reliable_dice(scores, reliability, output_dir / "dice_auc_barplot_reliable.png")
    plot_dice_auc_distribution(
        scores,
        summary["paired_tests_vs_reference"],
        reference_model,
        output_dir / "dice_auc_paired_tests.png",
    )
    example_contrast_ids = select_qualitative_contrasts(scores)
    _write_qualitative_figures(
        entries,
        predictions_by_model,
        targets,
        ibc_maps,
        output_dir,
        brain_mask,
        example_contrast_ids,
    )
    logger.info("Wrote benchmark report to %s", output_dir)
    return summary


def select_qualitative_contrasts(
    scores: list[PerContrastScore],
    limit: int = 3,
) -> list[str]:
    """Pick contrasts where Exp2Brain beats every other model.

    When more than ``limit`` contrasts win, three of them are drawn with
    ``random.Random(0)`` so the same scores always produce the same sample.
    When fewer win, the remaining slots are filled from Exp2Brain's next-highest
    Dice AUC, in that order.

    Args:
        scores (list[PerContrastScore]): Per-contrast scores for every model.
        limit (int): Number of contrasts to return.

    Returns:
        list[str]: Contrast ids. Sampled winners keep the random order.
    """
    dice_by_model: dict[str, dict[str, float]] = {}
    for score in scores:
        dice_by_model.setdefault(score.model, {})[score.contrast_id] = score.dice_auc
    exp2brain_scores = dice_by_model.get("exp2brain", {})
    winners: list[tuple[float, str]] = []
    remaining: list[tuple[float, str]] = []
    for contrast_id, exp2brain_dice in exp2brain_scores.items():
        beats_every_other_model = True
        for model_name in _COMPARISON_MODELS:
            other_dice = dice_by_model.get(model_name, {}).get(contrast_id)
            if other_dice is not None and not exp2brain_dice > other_dice:
                beats_every_other_model = False
                break
        if beats_every_other_model:
            winners.append((exp2brain_dice, contrast_id))
        else:
            remaining.append((exp2brain_dice, contrast_id))
    winners.sort(key=lambda item: (-item[0], item[1]))
    remaining.sort(key=lambda item: (-item[0], item[1]))
    if len(winners) > limit:
        sampled = random.Random(_QUALITATIVE_SAMPLE_SEED).sample(winners, limit)
        chosen = [contrast_id for _, contrast_id in sampled]
    else:
        chosen = [contrast_id for _, contrast_id in winners]
    for _, contrast_id in remaining:
        if len(chosen) >= limit:
            break
        chosen.append(contrast_id)
    return chosen


def _prediction_load_rank(folder_name: str) -> tuple[int, str]:
    priority = {
        "exp2brain": 0,
        "text2brain": 0,
        "ngohgia_text2brain": 1,
        "official_text2brain": 2,
    }
    return (priority.get(folder_name, 3), folder_name)


def load_saved_predictions(
    output_dir: Path,
    contrast_ids: set[str],
) -> dict[str, dict[str, np.ndarray]]:
    """Load cropped prediction NIfTIs written by a previous benchmark run.

    Args:
        output_dir (Path): Benchmark directory that contains ``predictions/``.
        contrast_ids (set[str]): Contrast ids to load. Missing files are skipped.

    Returns:
        dict[str, dict[str, np.ndarray]]: Maps keyed by model name, then contrast id.
    """
    import nibabel as nib

    predictions_root = output_dir / "predictions"
    if not predictions_root.is_dir():
        raise FileNotFoundError(f"No saved predictions at {predictions_root}")
    predictions_by_model: dict[str, dict[str, np.ndarray]] = {}
    model_dirs = sorted(
        (path for path in predictions_root.iterdir() if path.is_dir()),
        key=lambda path: _prediction_load_rank(path.name),
    )
    for model_dir in model_dirs:
        model_name = canonical_model_name(model_dir.name)
        if model_name in predictions_by_model:
            continue
        model_maps: dict[str, np.ndarray] = {}
        for contrast_id in contrast_ids:
            image_path = model_dir / f"{contrast_id}.nii.gz"
            if not image_path.is_file():
                continue
            model_maps[contrast_id] = np.asarray(nib.load(image_path).dataobj, dtype=np.float32)
        if model_maps:
            predictions_by_model[model_name] = model_maps
    if not predictions_by_model:
        raise FileNotFoundError(f"No prediction NIfTIs found under {predictions_root}")
    return predictions_by_model


def _benchmark_paths(config: BenchmarkConfig) -> tuple[Path, Path, Path]:
    repo_root = Path(config.repo_root).resolve()
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    registry_path = Path(config.registry_path)
    if not registry_path.is_absolute():
        registry_path = repo_root / registry_path
    return repo_root, output_dir, registry_path


def _write_qualitative_figures(
    entries,
    predictions_by_model: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    ibc_maps: dict[str, np.ndarray],
    output_dir: Path,
    brain_mask: np.ndarray,
    contrast_ids: list[str],
) -> None:
    selected = set(contrast_ids)
    _remove_replaced_glass_brains(output_dir, selected)
    plot_surface_montages(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask, selected
    )
    plot_dice_overlaps(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask, selected
    )
    plot_threshold_montages(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask, selected
    )
    plot_contrast_threshold_summaries(
        entries,
        predictions_by_model,
        targets,
        ibc_maps,
        output_dir,
        brain_mask,
        contrast_ids,
    )


def _remove_replaced_glass_brains(output_dir: Path, contrast_ids: set[str]) -> None:
    """Delete per-model glass PNGs and contrast folders that are no longer selected."""
    qualitative_dir = output_dir / "qualitative"
    if not qualitative_dir.is_dir():
        return
    selected_names = {contrast_id.lower() for contrast_id in contrast_ids}
    for path in qualitative_dir.iterdir():
        if path.is_dir() and path.name not in selected_names:
            shutil.rmtree(path)
            continue
        if not path.is_dir():
            continue
        for image_name in _GLASS_PNG_NAMES:
            image_path = path / image_name
            if image_path.is_file():
                image_path.unlink()


def regenerate_qualitative_figures(config: BenchmarkConfig) -> None:
    """Redraw glass brains and paper figures from saved predictions.

    Args:
        config (BenchmarkConfig): Uses ``registry_path``, ``output_dir``, and ``repo_root``.
    """
    repo_root, output_dir, registry_path = _benchmark_paths(config)
    entries = load_contrast_registry(registry_path)
    brain_mask = load_brain_mask(resolve_processed_path(repo_root, config.brain_mask_path))
    reference_image = cropped_reference_image()
    targets = load_hcp_maps(entries, repo_root, reference_image)
    ibc_maps = load_ibc_group_maps(
        entries,
        repo_root,
        output_dir.parent / "_cache" / "ibc_group",
        reference_image,
    )
    scores = _scores_from_table(output_dir / "per_contrast_scores.csv")
    reliability_path = output_dir / "reliability_by_contrast.csv"
    if reliability_path.is_file():
        reliability = _reliability_from_table(reliability_path)
    else:
        reliability = reliability_rows(entries, ibc_maps, targets, brain_mask)
    reference_model = "exp2brain"
    summary_path = output_dir / "summary.json"
    if summary_path.is_file():
        stored_reference = json.loads(summary_path.read_text()).get("reference_model", reference_model)
        reference_model = canonical_model_name(str(stored_reference))
    plot_reliable_dice(scores, reliability, output_dir / "dice_auc_barplot_reliable.png")
    other_models = [
        model_name
        for model_name in dict.fromkeys(score.model for score in scores)
        if model_name != reference_model
    ]
    plot_dice_auc_distribution(
        scores,
        paired_tests(reference_model, scores, other_models),
        reference_model,
        output_dir / "dice_auc_paired_tests.png",
    )
    contrast_ids = select_qualitative_contrasts(scores)
    predictions_by_model = load_saved_predictions(output_dir, set(contrast_ids))
    _write_qualitative_figures(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask, contrast_ids
    )
    logger.info("Rewrote qualitative figures in %s", output_dir / "qualitative")


def _scores_from_table(table_path: Path, canonicalize: bool = True) -> list[PerContrastScore]:
    import pandas as pd

    frame = pd.read_csv(table_path)
    scores: list[PerContrastScore] = []
    for row in frame.to_dict(orient="records"):
        pearson = row.get("pearson_r")
        if pearson is None or pd.isna(pearson):
            pearson_value = None
        else:
            pearson_value = float(pearson)
        failure_reason = row.get("failure_reason", "")
        if failure_reason is None or pd.isna(failure_reason):
            failure_reason = ""
        model_name = str(row["model"])
        if canonicalize:
            model_name = canonical_model_name(model_name)
        scores.append(
            PerContrastScore(
                contrast_id=str(row["contrast_id"]),
                query_text=str(row["query_text"]),
                model=model_name,
                dice_auc=float(row["dice_auc"]),
                pearson_r=pearson_value,
                failed=bool(row["failed"]),
                failure_reason=str(failure_reason),
            )
        )
    return scores


def _reliability_from_table(table_path: Path):
    import pandas as pd

    from src.benchmark.schemas import ReliabilityRow

    frame = pd.read_csv(table_path)
    rows = []
    for row in frame.to_dict(orient="records"):
        rows.append(
            ReliabilityRow(
                contrast_id=str(row["contrast_id"]),
                query_text=str(row["query_text"]),
                dice_auc=float(row["dice_auc"]),
                reliable=bool(row["reliable"]),
            )
        )
    return rows


def refresh_neurosynth_scores(config: BenchmarkConfig) -> None:
    """Replace Neurosynth maps and scores, keeping every other model's results.

    Args:
        config (BenchmarkConfig): Benchmark settings. ``our_runs`` are not loaded.
    """
    repo_root, output_dir, registry_path = _benchmark_paths(config)
    score_table = output_dir / "per_contrast_scores.csv"
    if not score_table.is_file():
        raise FileNotFoundError(f"No existing scores at {score_table}")
    entries = load_contrast_registry(registry_path)
    brain_mask = load_brain_mask(resolve_processed_path(repo_root, config.brain_mask_path))
    reference_image = cropped_reference_image()
    targets = load_hcp_maps(entries, repo_root, reference_image)
    ibc_maps = load_ibc_group_maps(
        entries,
        repo_root,
        output_dir.parent / "_cache" / "ibc_group",
        reference_image,
    )
    reliability = reliability_rows(entries, ibc_maps, targets, brain_mask)
    data_dir = Path(config.neurosynth_data_dir)
    if not data_dir.is_absolute():
        data_dir = repo_root / data_dir
    predictor = NeurosynthPredictor(data_dir)
    query_rows = [(entry.contrast_id, entry.query_text) for entry in entries]
    queries = [query_text for _, query_text in query_rows]
    logger.info("Recomputing Neurosynth maps for %s contrasts", len(queries))
    volumes, failures = _predict_batch(predictor, queries)
    neurosynth_scores, neurosynth_maps = _score_volumes(
        predictor.name,
        query_rows,
        volumes,
        failures,
        targets,
        brain_mask,
        output_dir / "predictions",
    )
    kept_scores = [
        score for score in _scores_from_table(score_table) if score.model != "neurosynth"
    ]
    scores = kept_scores + neurosynth_scores
    contrast_ids = {entry.contrast_id for entry in entries}
    predictions_by_model = load_saved_predictions(output_dir, contrast_ids)
    predictions_by_model["neurosynth"] = neurosynth_maps
    summary_path = output_dir / "summary.json"
    reference_model = scores[0].model
    if summary_path.is_file():
        reference_model = canonical_model_name(
            json.loads(summary_path.read_text()).get("reference_model", reference_model)
        )
    write_score_tables(scores, reliability, output_dir)
    write_summary(
        scores,
        reliability,
        predictions_by_model,
        targets,
        brain_mask,
        reference_model,
        output_dir,
    )
    plot_reliable_dice(scores, reliability, output_dir / "dice_auc_barplot_reliable.png")
    logger.info("Updated Neurosynth scores in %s", output_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args()
    if args.qualitative_only and args.neurosynth_only:
        raise SystemExit("Choose only one of --qualitative-only or --neurosynth-only")
    config = config_from_args(args)
    if args.neurosynth_only:
        refresh_neurosynth_scores(config)
        return
    if args.qualitative_only:
        regenerate_qualitative_figures(config)
        return
    run_benchmark(config)


if __name__ == "__main__":
    main()
