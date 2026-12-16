"""Run the external HCP/IBC text-to-brain benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import traceback
from pathlib import Path

import numpy as np

from src.benchmark.io import load_contrast_registry, load_hcp_maps, load_ibc_group_maps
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
    plot_fig4_surface_montages,
    plot_fig_s1_dice_overlaps,
    plot_qualitative_glass_brains,
    plot_reliable_dice,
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
LEGACY_MODEL_NAMES = {"official_text2brain": "ngohgia_text2brain"}
NGOHGIA_CHECKPOINT = "outputs/external_benchmark/_cache/ngohgia_text2brain/text2brain.safetensors"


def canonical_model_name(model_name: str) -> str:
    """Map the old official-Text2Brain label onto the ngohgia name.

    Args:
        model_name (str): Model folder or score-table name.

    Returns:
        str: Canonical name used in new reports.
    """
    return LEGACY_MODEL_NAMES.get(model_name, model_name)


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
        default="ngohgia_text2brain,neuroquery,neurosynth,mean_train_map",
    )
    parser.add_argument(
        "--train-maps-glob",
        default="data/processed/activation_maps/**/*.npy",
    )
    parser.add_argument("--output-dir", default="outputs/external_benchmark/pooler_v1")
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
        help="Redraw glass brains and paper figures from saved predictions.",
    )
    parser.add_argument(
        "--neurosynth-only",
        action="store_true",
        help="Recompute Neurosynth predictions and scores without rerunning other models.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    our_runs = args.our_run or [DEFAULT_OUR_RUN]
    baselines = [name.strip() for name in args.baselines.split(",") if name.strip()]
    return BenchmarkConfig(
        registry_path=args.registry,
        our_runs=our_runs,
        our_checkpoint=args.our_checkpoint,
        baselines=baselines,
        train_maps_glob=args.train_maps_glob,
        output_dir=args.output_dir,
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
            elif baseline in {"official_text2brain", "ngohgia_text2brain"}:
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
    brain_mask = load_brain_mask(repo_root / "data/processed/activation_maps/brain_mask.npy")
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
    _write_qualitative_figures(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask
    )
    logger.info("Wrote benchmark report to %s", output_dir)
    return summary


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
    for model_dir in sorted(path for path in predictions_root.iterdir() if path.is_dir()):
        model_name = canonical_model_name(model_dir.name)
        if model_name in predictions_by_model and model_dir.name in LEGACY_MODEL_NAMES:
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
) -> None:
    plot_qualitative_glass_brains(
        entries, predictions_by_model, targets, output_dir, brain_mask
    )
    plot_fig4_surface_montages(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask
    )
    plot_fig_s1_dice_overlaps(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask
    )


def regenerate_qualitative_figures(config: BenchmarkConfig) -> None:
    """Redraw glass brains and paper figures from saved predictions.

    Args:
        config (BenchmarkConfig): Uses ``registry_path``, ``output_dir``, and ``repo_root``.
    """
    repo_root, output_dir, registry_path = _benchmark_paths(config)
    entries = load_contrast_registry(registry_path)
    brain_mask = load_brain_mask(repo_root / "data/processed/activation_maps/brain_mask.npy")
    reference_image = cropped_reference_image()
    targets = load_hcp_maps(entries, repo_root, reference_image)
    ibc_maps = load_ibc_group_maps(
        entries,
        repo_root,
        output_dir.parent / "_cache" / "ibc_group",
        reference_image,
    )
    contrast_ids = {entry.contrast_id for entry in entries if entry.paper_in_fig4}
    predictions_by_model = load_saved_predictions(output_dir, contrast_ids)
    _write_qualitative_figures(
        entries, predictions_by_model, targets, ibc_maps, output_dir, brain_mask
    )
    logger.info("Rewrote qualitative figures in %s", output_dir / "qualitative")


def _scores_from_table(table_path: Path) -> list[PerContrastScore]:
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
        scores.append(
            PerContrastScore(
                contrast_id=str(row["contrast_id"]),
                query_text=str(row["query_text"]),
                model=canonical_model_name(str(row["model"])),
                dice_auc=float(row["dice_auc"]),
                pearson_r=pearson_value,
                failed=bool(row["failed"]),
                failure_reason=str(failure_reason),
            )
        )
    return scores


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
    brain_mask = load_brain_mask(repo_root / "data/processed/activation_maps/brain_mask.npy")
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
