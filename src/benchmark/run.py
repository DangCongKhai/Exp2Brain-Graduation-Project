"""Run the external HCP/IBC text-to-brain benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import shutil
import traceback
from pathlib import Path

import numpy as np

from src.benchmark.io import load_contrast_registry, load_hcp_maps, load_ibc_group_maps
from src.dataset_paths import resolve_processed_path
from src.benchmark.metrics import dice_auc, masked_pearson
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
_CACHED_BASELINE_MODELS = frozenset({"text2brain", "neuroquery", "neurosynth"})
_BASELINE_CACHE_VERSION = 2
_KNOWN_MODEL_NAMES = {
    "exp2brain",
    "text2brain",
    "neuroquery",
    "neurosynth",
    "mean_train_map",
}
_TEXT2BRAIN_ALIASES = {"official_text2brain", "ngohgia_text2brain"}
_COMPARISON_MODELS = ("text2brain", "neuroquery", "neurosynth", "mean_train_map")
_LABEL_CONNECTORS = frozenset({"a", "an", "and", "of", "the", "to", "versus", "vs"})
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


def brain_mask_for_run(run: str | Path, repo_root: Path) -> str:
    """Read the brain mask recorded for a checkpoint.

    Args:
        run (str | Path): Run directory that may contain ``train_config.json``.
        repo_root (Path): Repository root.

    Returns:
        str: Brain-mask path relative to the repo.
    """
    from src.training.config import load_train_config

    run_dir = Path(run)
    if not run_dir.is_absolute():
        run_dir = repo_root / run_dir
    config_path = run_dir / "train_config.json"
    if not config_path.is_file():
        return "data/v4_short_query/processed/activation_maps/brain_mask.npy"
    return load_train_config(config_path).brain_mask_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        default="data/external/benchmark/hcp_ibc_contrast_registry.json",
    )
    parser.add_argument(
        "--output-dir",
        help="Override the report directory for an alternate benchmark registry.",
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
        help="Optionally restrict the mean baseline to matching files within the run's training split.",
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
    brain_mask_path = brain_mask_for_run(our_runs[0], repo_root)
    return BenchmarkConfig(
        registry_path=args.registry,
        our_runs=our_runs,
        our_checkpoint=args.our_checkpoint,
        baselines=baselines,
        train_maps_glob=args.train_maps_glob,
        brain_mask_path=brain_mask_path,
        output_dir=args.output_dir or str(output_dir_for_run(our_runs[0], repo_root)),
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
    save_maps: bool = True,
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
        if save_maps:
            save_cropped_nifti(
                volume, prediction_dir / model_name / f"{contrast_id}.nii.gz"
            )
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


def baseline_prediction_cache_dir(repo_root: Path) -> Path:
    """Return the shared directory for fixed baseline maps.

    Args:
        repo_root (Path): Repository root.

    Returns:
        Path: ``outputs/external_benchmark/_cache/baseline_predictions``.
    """
    return (
        repo_root
        / "outputs"
        / "external_benchmark"
        / "_cache"
        / "baseline_predictions"
    )


def ibc_group_cache_dir(repo_root: Path) -> Path:
    """Return the shared IBC group-map cache.

    Args:
        repo_root (Path): Repository root.

    Returns:
        Path: ``outputs/external_benchmark/_cache/ibc_group``.
    """
    return repo_root / "outputs" / "external_benchmark" / "_cache" / "ibc_group"


def baseline_query_digest(query_text: str) -> str:
    """Return a short stable key for one query sentence.

    Args:
        query_text (str): Exact query text scored by the benchmark.

    Returns:
        str: First 16 hex characters of the SHA-256 digest.
    """
    return hashlib.sha256(query_text.encode("utf-8")).hexdigest()[:16]


def baseline_map_path(
    cache_dir: Path, model_name: str, contrast_id: str, query_text: str
) -> Path:
    """Return the cached NIfTI path for one baseline query.

    Args:
        cache_dir (Path): Shared baseline prediction cache root.
        model_name (str): Canonical baseline name.
        contrast_id (str): Contrast identifier.
        query_text (str): Exact query text.

    Returns:
        Path: Cached ``.nii.gz`` path.
    """
    return (
        cache_dir
        / model_name
        / baseline_query_digest(query_text)
        / f"{contrast_id}.nii.gz"
    )


def _baseline_manifest_path(cache_dir: Path, model_name: str) -> Path:
    return cache_dir / model_name / "manifest.json"


def _load_baseline_manifest(manifest_path: Path) -> dict:
    empty_manifest = {"cache_version": _BASELINE_CACHE_VERSION, "entries": {}}
    if not manifest_path.is_file():
        return empty_manifest
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("cache_version") != _BASELINE_CACHE_VERSION:
        return empty_manifest
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        return empty_manifest
    return {"cache_version": _BASELINE_CACHE_VERSION, "entries": entries}


def _write_baseline_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_cached_baseline_volume(image_path: Path) -> np.ndarray:
    import nibabel as nib

    return np.asarray(nib.load(image_path).dataobj, dtype=np.float32)


def store_baseline_predictions(
    model_name: str,
    query_rows: list[tuple[str, str]],
    volumes: list[np.ndarray | None],
    failures: list[str],
    cache_dir: Path,
) -> None:
    """Write predicted baseline maps and vocabulary misses into the shared cache.

    Args:
        model_name (str): ``text2brain``, ``neuroquery``, or ``neurosynth``.
        query_rows (list[tuple[str, str]]): Contrast id and query text pairs.
        volumes (list[np.ndarray | None]): Predicted maps, or ``None`` on failure.
        failures (list[str]): Failure reason for each query.
        cache_dir (Path): Shared baseline prediction cache root.
    """
    manifest_path = _baseline_manifest_path(cache_dir, model_name)
    manifest = _load_baseline_manifest(manifest_path)
    entries = manifest["entries"]
    for (contrast_id, query_text), volume, failure in zip(
        query_rows, volumes, failures, strict=True
    ):
        contrast_entries = entries.setdefault(contrast_id, {})
        if not isinstance(contrast_entries, dict) or "query_text" in contrast_entries:
            contrast_entries = {}
            entries[contrast_id] = contrast_entries
        contrast_entries[baseline_query_digest(query_text)] = {
            "query_text": query_text,
            "failed": volume is None,
            "failure_reason": failure if volume is None else "",
        }
        if volume is not None:
            save_cropped_nifti(
                volume,
                baseline_map_path(cache_dir, model_name, contrast_id, query_text),
            )
    _write_baseline_manifest(manifest_path, manifest)


def predict_cached_baseline(
    predictor,
    query_rows: list[tuple[str, str]],
    cache_dir: Path,
) -> tuple[list[np.ndarray | None], list[str]]:
    """Predict baseline maps, reusing a cache hit for the same query text.

    A cache entry matches only when the model, contrast id, query text, and
    cache version all agree. A vocabulary miss is stored as a failure so the
    same query is not predicted again.

    Args:
        predictor: Baseline with ``name`` and ``predict`` or ``predict_one``.
        query_rows (list[tuple[str, str]]): Contrast id and query text pairs.
        cache_dir (Path): Shared baseline prediction cache root.

    Returns:
        tuple: Volumes aligned with ``query_rows``, and failure strings.
    """
    model_name = predictor.name
    manifest = _load_baseline_manifest(_baseline_manifest_path(cache_dir, model_name))
    entries = manifest["entries"]
    volumes: list[np.ndarray | None] = [None] * len(query_rows)
    failures = [""] * len(query_rows)
    miss_indexes: list[int] = []
    for index, (contrast_id, query_text) in enumerate(query_rows):
        contrast_entries = entries.get(contrast_id)
        entry = None
        if isinstance(contrast_entries, dict):
            entry = contrast_entries.get(baseline_query_digest(query_text))
        if not isinstance(entry, dict) or entry.get("query_text") != query_text:
            miss_indexes.append(index)
            continue
        if entry.get("failed"):
            failures[index] = str(entry.get("failure_reason") or "cached failure")
            continue
        image_path = baseline_map_path(
            cache_dir, model_name, contrast_id, query_text
        )
        if not image_path.is_file():
            miss_indexes.append(index)
            continue
        volumes[index] = _load_cached_baseline_volume(image_path)
    if not miss_indexes:
        return volumes, failures
    missed_rows = [query_rows[index] for index in miss_indexes]
    missed_queries = [query_text for _, query_text in missed_rows]
    predicted_volumes, predicted_failures = _predict_batch(predictor, missed_queries)
    for index, volume, failure in zip(
        miss_indexes, predicted_volumes, predicted_failures, strict=True
    ):
        volumes[index] = volume
        failures[index] = failure
    store_baseline_predictions(
        model_name,
        missed_rows,
        predicted_volumes,
        predicted_failures,
        cache_dir,
    )
    return volumes, failures


def _cached_baseline_entry(
    cache_dir: Path, model_name: str, contrast_id: str, query_text: str
) -> dict | None:
    manifest = _load_baseline_manifest(_baseline_manifest_path(cache_dir, model_name))
    contrast_entries = manifest["entries"].get(contrast_id)
    if not isinstance(contrast_entries, dict):
        return None
    entry = contrast_entries.get(baseline_query_digest(query_text))
    if not isinstance(entry, dict) or entry.get("query_text") != query_text:
        return None
    return entry


def _baseline_prediction_file(predictions_root: Path, model_name: str, contrast_id: str) -> Path | None:
    folder_names = [model_name]
    if model_name == "text2brain":
        folder_names.extend(["official_text2brain", "ngohgia_text2brain"])
    for folder_name in folder_names:
        image_path = predictions_root / folder_name / f"{contrast_id}.nii.gz"
        if image_path.is_file():
            return image_path
    return None


def import_saved_baseline_predictions(repo_root: Path) -> int:
    """Copy previously saved baseline maps into the shared cache.

    Newer benchmark folders are read first. A query already in the cache is
    left unchanged, so an older Text2Brain map does not replace a newer one.

    Args:
        repo_root (Path): Repository root.

    Returns:
        int: Number of contrast rows written into the cache.
    """
    benchmark_root = repo_root / "outputs" / "external_benchmark"
    cache_dir = baseline_prediction_cache_dir(repo_root)
    score_tables = sorted(
        benchmark_root.glob("**/per_contrast_scores.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    imported = 0
    for score_table in score_tables:
        predictions_root = score_table.parent / "predictions"
        with score_table.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        pending: dict[str, list[tuple[tuple[str, str], np.ndarray | None, str]]] = {}
        for row in rows:
            model_name = canonical_model_name(row["model"])
            if model_name not in _CACHED_BASELINE_MODELS:
                continue
            contrast_id = row["contrast_id"]
            query_text = row["query_text"]
            if _cached_baseline_entry(cache_dir, model_name, contrast_id, query_text):
                continue
            failed = str(row.get("failed", "")).lower() == "true"
            image_path = _baseline_prediction_file(
                predictions_root, model_name, contrast_id
            )
            if failed:
                volume = None
                failure = row.get("failure_reason") or "cached failure"
            elif image_path is None:
                continue
            else:
                volume = _load_cached_baseline_volume(image_path)
                failure = ""
            pending.setdefault(model_name, []).append(
                ((contrast_id, query_text), volume, failure)
            )
        for model_name, items in pending.items():
            store_baseline_predictions(
                model_name,
                [query_row for query_row, _, _ in items],
                [volume for _, volume, _ in items],
                [failure for _, _, failure in items],
                cache_dir,
            )
            imported += len(items)
    return imported


def remove_duplicate_baseline_predictions(repo_root: Path) -> int:
    """Delete per-run baseline folders whose maps already live in the shared cache.

    A folder is kept when any saved map differs from the cached map for the
    same query. Those older Text2Brain maps stay with their original report.

    Args:
        repo_root (Path): Repository root.

    Returns:
        int: Number of duplicate model folders removed.
    """
    benchmark_root = repo_root / "outputs" / "external_benchmark"
    cache_dir = baseline_prediction_cache_dir(repo_root)
    removed = 0
    for score_table in benchmark_root.glob("**/per_contrast_scores.csv"):
        predictions_root = score_table.parent / "predictions"
        if not predictions_root.is_dir():
            continue
        with score_table.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for model_dir in list(predictions_root.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = canonical_model_name(model_dir.name)
            if model_name not in _CACHED_BASELINE_MODELS:
                continue
            model_rows = [
                row
                for row in rows
                if canonical_model_name(row["model"]) == model_name
            ]
            if not model_rows or not _baseline_folder_matches_cache(
                model_dir, model_name, model_rows, cache_dir
            ):
                continue
            shutil.rmtree(model_dir)
            removed += 1
    nested_ibc = (
        benchmark_root / "v5_relaxed_short_query_tags" / "_cache" / "ibc_group"
    )
    shared_ibc = ibc_group_cache_dir(repo_root)
    if nested_ibc.is_dir() and _directories_match(nested_ibc, shared_ibc):
        shutil.rmtree(nested_ibc.parent)
    return removed


def _baseline_folder_matches_cache(
    model_dir: Path,
    model_name: str,
    model_rows: list[dict],
    cache_dir: Path,
) -> bool:
    for row in model_rows:
        contrast_id = row["contrast_id"]
        query_text = row["query_text"]
        entry = _cached_baseline_entry(cache_dir, model_name, contrast_id, query_text)
        if entry is None:
            return False
        image_path = model_dir / f"{contrast_id}.nii.gz"
        failed = str(row.get("failed", "")).lower() == "true"
        if failed or entry.get("failed"):
            if image_path.is_file() or not (failed and entry.get("failed")):
                return False
            continue
        if not image_path.is_file():
            continue
        cached_path = baseline_map_path(
            cache_dir, model_name, contrast_id, query_text
        )
        if not cached_path.is_file():
            return False
        if image_path.read_bytes() != cached_path.read_bytes():
            return False
    return True


def _directories_match(left: Path, right: Path) -> bool:
    if not right.is_dir():
        return False
    left_files = sorted(path.name for path in left.iterdir() if path.is_file())
    right_files = sorted(path.name for path in right.iterdir() if path.is_file())
    if left_files != right_files:
        return False
    return all(
        (left / name).read_bytes() == (right / name).read_bytes()
        for name in left_files
    )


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
    from src.benchmark.predictors import (
        MeanTrainingMapPredictor,
        NeuroQueryPredictor,
        NeurosynthPredictor,
        OfficialText2BrainPredictor,
        OurModelPredictor,
        training_map_paths,
    )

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
                if len(config.our_runs) != 1:
                    raise ValueError("The mean-map baseline requires exactly one training run")
                run_dir = repo_root / config.our_runs[0]
                paths = training_map_paths(run_dir, repo_root, config.train_maps_glob)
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
        ibc_group_cache_dir(repo_root),
        reference_image,
    )
    reliability = reliability_rows(entries, ibc_maps, targets, brain_mask)
    import_saved_baseline_predictions(repo_root)
    predictors = build_predictors(config, repo_root, reference_image)
    if not predictors:
        raise RuntimeError("No predictors were loaded")
    query_rows = [(entry.contrast_id, entry.query_text) for entry in entries]
    queries = [query_text for _, query_text in query_rows]
    baseline_cache_dir = baseline_prediction_cache_dir(repo_root)
    scores: list[PerContrastScore] = []
    predictions_by_model: dict[str, dict[str, np.ndarray]] = {}
    for predictor in predictors:
        logger.info("Predicting with %s", predictor.name)
        if isinstance(predictor, _FailedPredictor):
            volumes = predictor.predict(queries)
            failures = [predictor.failure_reason() for _ in queries]
        else:
            try:
                if predictor.name in _CACHED_BASELINE_MODELS:
                    volumes, failures = predict_cached_baseline(
                        predictor, query_rows, baseline_cache_dir
                    )
                else:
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
            save_maps=predictor.name not in _CACHED_BASELINE_MODELS,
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
    example_contrast_ids = select_qualitative_contrasts(scores, ibc_contrasts=set(ibc_maps))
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
    *,
    ibc_contrasts: set[str] | None = None,
) -> list[str]:
    """Rank winners first, then prefer IBC-backed examples with high Dice AUC.

    Pick at most one contrast per HCP task family and skip labels with
    overlapping keywords. Return fewer than the limit if needed to preserve
    diversity. Comparisons with only failed or absent baselines are not wins.
    """
    if limit <= 0:
        return []
    by_contrast: dict[str, dict[str, PerContrastScore]] = {}
    for score in scores:
        by_contrast.setdefault(score.contrast_id, {})[score.model] = score
    candidates = []
    for contrast_id, models in by_contrast.items():
        ours = models.get("exp2brain")
        if ours is None or ours.failed or not np.isfinite(ours.dice_auc):
            continue
        scores_to_beat = [
            models[name].dice_auc for name in _COMPARISON_MODELS
            if name in models and not models[name].failed and np.isfinite(models[name].dice_auc)
        ]
        wins = bool(scores_to_beat) and ours.dice_auc > max(scores_to_beat)
        has_ibc = contrast_id in (ibc_contrasts or set())
        words = set(re.findall(r"[a-z0-9]+", ours.query_text.casefold())) - _LABEL_CONNECTORS
        family = contrast_id.split("_", 1)[0].casefold()
        candidates.append((not wins, not has_ibc, -ours.dice_auc, contrast_id, family, words))
    chosen: list[str] = []
    families: set[str] = set()
    keywords: set[str] = set()
    for _, _, _, contrast_id, family, words in sorted(candidates):
        if family in families or not keywords.isdisjoint(words):
            continue
        chosen.append(contrast_id)
        families.add(family)
        keywords.update(words)
        if len(chosen) == limit:
            break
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
    _load_cached_baselines_for_report(output_dir, contrast_ids, predictions_by_model)
    if not predictions_by_model:
        raise FileNotFoundError(f"No prediction NIfTIs found under {predictions_root}")
    return predictions_by_model


def _load_cached_baselines_for_report(
    output_dir: Path,
    contrast_ids: set[str],
    predictions_by_model: dict[str, dict[str, np.ndarray]],
) -> None:
    """Fill missing baseline maps from the shared cache.

    Args:
        output_dir (Path): Benchmark directory that contains the score table.
        contrast_ids (set[str]): Contrast ids to load.
        predictions_by_model (dict): Maps already loaded from the run folder.
    """
    score_table = output_dir / "per_contrast_scores.csv"
    if not score_table.is_file():
        return
    benchmark_root = output_dir.parent
    if output_dir.name.startswith("seed"):
        benchmark_root = output_dir.parent.parent
    cache_dir = benchmark_root / "_cache" / "baseline_predictions"
    with score_table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for model_name in _CACHED_BASELINE_MODELS:
        if model_name in predictions_by_model:
            continue
        model_maps: dict[str, np.ndarray] = {}
        for row in rows:
            if canonical_model_name(row["model"]) != model_name:
                continue
            contrast_id = row["contrast_id"]
            if contrast_id not in contrast_ids:
                continue
            query_text = row["query_text"]
            entry = _cached_baseline_entry(
                cache_dir, model_name, contrast_id, query_text
            )
            if entry is None or entry.get("failed"):
                continue
            image_path = baseline_map_path(
                cache_dir, model_name, contrast_id, query_text
            )
            if image_path.is_file():
                model_maps[contrast_id] = _load_cached_baseline_volume(image_path)
        if model_maps:
            predictions_by_model[model_name] = model_maps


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
        ibc_group_cache_dir(repo_root),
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
    contrast_ids = select_qualitative_contrasts(scores, ibc_contrasts=set(ibc_maps))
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
        ibc_group_cache_dir(repo_root),
        reference_image,
    )
    reliability = reliability_rows(entries, ibc_maps, targets, brain_mask)
    data_dir = Path(config.neurosynth_data_dir)
    if not data_dir.is_absolute():
        data_dir = repo_root / data_dir
    from src.benchmark.predictors import NeurosynthPredictor

    predictor = NeurosynthPredictor(data_dir)
    query_rows = [(entry.contrast_id, entry.query_text) for entry in entries]
    queries = [query_text for _, query_text in query_rows]
    logger.info("Recomputing Neurosynth maps for %s contrasts", len(queries))
    volumes, failures = _predict_batch(predictor, queries)
    store_baseline_predictions(
        predictor.name,
        query_rows,
        volumes,
        failures,
        baseline_prediction_cache_dir(repo_root),
    )
    neurosynth_scores, neurosynth_maps = _score_volumes(
        predictor.name,
        query_rows,
        volumes,
        failures,
        targets,
        brain_mask,
        output_dir / "predictions",
        save_maps=False,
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
