#!/usr/bin/env python3
"""Summarize HCP/IBC benchmark seeds and apply the pre-registered criteria."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from src.benchmark.metrics import correlation_matrix

REFERENCE_MODEL = "exp2brain"
TEXT2BRAIN_MODEL = "text2brain"
NEUROQUERY_MODEL = "neuroquery"
LOWER_IS_BETTER = frozenset({"mean_between_query_corr"})
SUMMARY_METRICS = (
    "mean_dice_auc_all",
    "mean_dice_auc_reliable",
    "mean_pearson_all",
    "mean_pearson_reliable",
    "pairwise_accuracy",
    "mean_between_query_corr",
)
SCORE_COLUMNS = ("dice_auc", "pearson_r")
N_SEEDS_REQUIRED = 5
DICE_WINS_REQUIRED = 4
PAIRWISE_FLOOR = -0.05
BETWEEN_QUERY_CEILING = 0.70


def holm_adjust(p_values: list[float | None]) -> list[float | None]:
    """Holm step-down adjustment, keeping ``None`` p-values unadjusted.

    Args:
        p_values (list[float | None]): Raw p-values in baseline order.

    Returns:
        list[float | None]: Adjusted p-values in the same order.
    """
    present = [(index, value) for index, value in enumerate(p_values) if value is not None]
    adjusted: list[float | None] = [None] * len(p_values)
    order = sorted(present, key=lambda item: item[1])
    running = 0.0
    comparisons = len(order)
    for rank, (index, value) in enumerate(order):
        running = max(running, min(1.0, (comparisons - rank) * value))
        adjusted[index] = running
    return adjusted


def pairwise_accuracy_from_similarity(similarities: np.ndarray) -> float | None:
    """Mitchell identification accuracy from a prediction-target correlation matrix.

    Args:
        similarities (np.ndarray): ``corr(prediction_i, target_j)``.

    Returns:
        float | None: Mean fraction of other targets beaten by the true target.
    """
    if similarities.shape[0] < 2:
        return None
    accuracies = []
    for row_index in range(similarities.shape[0]):
        diagonal = similarities[row_index, row_index]
        if not np.isfinite(diagonal):
            continue
        others = np.delete(similarities[row_index], row_index)
        others = others[np.isfinite(others)]
        if others.size == 0:
            continue
        accuracies.append(float(np.mean(diagonal > others)))
    if not accuracies:
        return None
    return float(np.mean(accuracies))


def bootstrap_pairwise_difference(
    reference: np.ndarray,
    other: np.ndarray,
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> dict:
    """Bootstrap a contrast resample of one pairwise accuracy minus another.

    Args:
        reference (np.ndarray): Correlation matrix for the model under test.
        other (np.ndarray): Correlation matrix for the baseline.
        n_resamples (int): Number of contrast resamples.
        rng (np.random.Generator): Random source, so the interval is repeatable.

    Returns:
        dict: Mean difference and the 95% interval.
    """
    n_contrasts = reference.shape[0]
    differences = np.empty(n_resamples, dtype=np.float64)
    for draw in range(n_resamples):
        chosen = rng.integers(0, n_contrasts, size=n_contrasts)
        differences[draw] = pairwise_accuracy_from_similarity(
            reference[np.ix_(chosen, chosen)]
        ) - pairwise_accuracy_from_similarity(other[np.ix_(chosen, chosen)])
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "mean": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_resamples": n_resamples,
    }


def _metric_summary(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "n": int(array.size),
        "values": [float(value) for value in array],
    }


def _beats(metric: str, ours: float, baseline: float) -> bool:
    if metric in LOWER_IS_BETTER:
        return ours < baseline
    return ours > baseline


def seed_directories(benchmark_root: Path) -> list[Path]:
    """Return ``seed*`` folders that contain a summary, in seed order.

    Args:
        benchmark_root (Path): ``outputs/external_benchmark/<experiment>``.

    Returns:
        list[Path]: Seed directories.
    """
    directories = [
        path for path in benchmark_root.glob("seed*") if (path / "summary.json").is_file()
    ]
    return sorted(directories, key=lambda path: int(path.name.removeprefix("seed")))


def read_score_rows(path: Path) -> list[dict[str, str]]:
    """Read one ``per_contrast_scores.csv``.

    Args:
        path (Path): Score table.

    Returns:
        list[dict[str, str]]: Rows as written by the benchmark.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def average_contrast_scores(
    score_rows: list[list[dict[str, str]]],
    model: str,
    column: str,
) -> dict[str, float]:
    """Average one score column over seeds for each contrast.

    Args:
        score_rows (list[list[dict[str, str]]]): One score table per seed.
        model (str): Model name in the ``model`` column.
        column (str): ``dice_auc`` or ``pearson_r``.

    Returns:
        dict[str, float]: Contrast id to the mean score.
    """
    buckets: dict[str, list[float]] = {}
    for rows in score_rows:
        for row in rows:
            if row.get("model") != model or row.get("failed") == "True":
                continue
            raw = row.get(column) or ""
            if raw == "":
                continue
            buckets.setdefault(row["contrast_id"], []).append(float(raw))
    return {
        contrast_id: float(np.mean(values))
        for contrast_id, values in buckets.items()
    }


def paired_contrast_test(reference: dict[str, float], other: dict[str, float]) -> dict:
    """Paired t-test and Wilcoxon test of one model's contrasts against another's.

    Args:
        reference (dict[str, float]): Seed-averaged scores for our model.
        other (dict[str, float]): Seed-averaged scores for one baseline.

    Returns:
        dict: Test statistics. p-values are raw; Holm adjustment is applied later.
    """
    shared = sorted(set(reference) & set(other))
    reference_values = np.asarray([reference[contrast_id] for contrast_id in shared])
    other_values = np.asarray([other[contrast_id] for contrast_id in shared])
    result = {
        "n": len(shared),
        "t": None,
        "t_p": None,
        "wilcoxon": None,
        "wilcoxon_p": None,
    }
    if len(shared) < 2:
        return result
    t_test = stats.ttest_rel(reference_values, other_values)
    result["t"] = float(t_test.statistic)
    result["t_p"] = float(t_test.pvalue)
    differences = reference_values - other_values
    if np.allclose(differences, 0):
        result["wilcoxon"] = 0.0
        result["wilcoxon_p"] = 1.0
        return result
    wilcoxon = stats.wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
    result["wilcoxon"] = float(wilcoxon.statistic)
    result["wilcoxon_p"] = float(wilcoxon.pvalue)
    return result


def aggregate_seed_results(
    summaries: list[dict],
    score_rows: list[list[dict[str, str]]],
    similarity_by_model: dict[str, np.ndarray] | None = None,
    *,
    reference: str = REFERENCE_MODEL,
    n_bootstrap: int = 2000,
    rng: np.random.Generator | None = None,
) -> dict:
    """Combine seed summaries, contrast scores, and optional correlation matrices.

    Args:
        summaries (list[dict]): One ``summary.json`` payload per seed, in seed order.
        score_rows (list[list[dict[str, str]]]): Matching per-contrast tables.
        similarity_by_model (dict[str, np.ndarray] | None): Correlation matrices.
            The reference matrix is already averaged over seeds.
        reference (str): Model the criteria are about.
        n_bootstrap (int): Contrast resamples for the pairwise interval.
        rng (np.random.Generator | None): Bootstrap random source.

    Returns:
        dict: Metrics, win counts, paired tests, bootstrap intervals, and criteria.
    """
    if not summaries:
        raise ValueError("No seed summaries to aggregate.")
    baselines = [
        model for model in summaries[0]["models"] if model != reference
    ]
    metrics: dict[str, dict] = {}
    for model in [reference, *baselines]:
        metrics[model] = {}
        for metric in SUMMARY_METRICS:
            values = []
            for summary in summaries:
                value = summary["models"].get(model, {}).get(metric)
                if value is not None:
                    values.append(float(value))
            metrics[model][metric] = _metric_summary(values)

    seed_wins = {}
    for baseline in baselines:
        seed_wins[baseline] = {}
        for metric in SUMMARY_METRICS:
            wins = 0
            compared = 0
            for summary in summaries:
                ours = summary["models"].get(reference, {}).get(metric)
                theirs = summary["models"].get(baseline, {}).get(metric)
                if ours is None or theirs is None:
                    continue
                compared += 1
                wins += int(_beats(metric, float(ours), float(theirs)))
            seed_wins[baseline][metric] = {"wins": wins, "compared": compared}

    paired_tests: dict[str, dict] = {}
    for column in SCORE_COLUMNS:
        reference_scores = average_contrast_scores(score_rows, reference, column)
        tests = {}
        raw_p = []
        for baseline in baselines:
            test = paired_contrast_test(
                reference_scores,
                average_contrast_scores(score_rows, baseline, column),
            )
            tests[baseline] = test
            raw_p.append(test["wilcoxon_p"])
        for baseline, adjusted in zip(baselines, holm_adjust(raw_p)):
            tests[baseline]["wilcoxon_p_holm"] = adjusted
        paired_tests[column] = tests

    bootstrap = {}
    if similarity_by_model and reference in similarity_by_model:
        generator = rng or np.random.default_rng(0)
        for baseline in (TEXT2BRAIN_MODEL, NEUROQUERY_MODEL):
            if baseline not in similarity_by_model:
                continue
            bootstrap[baseline] = bootstrap_pairwise_difference(
                similarity_by_model[reference],
                similarity_by_model[baseline],
                n_resamples=n_bootstrap,
                rng=generator,
            )

    report = {
        "n_seeds": len(summaries),
        "reference_model": reference,
        "metrics": metrics,
        "seed_wins": seed_wins,
        "paired_tests": paired_tests,
        "pairwise_bootstrap": bootstrap,
    }
    report["criteria"] = evaluate_criteria(report)
    report["per_contrast_pearson"] = _ranked_contrast_scores(
        average_contrast_scores(score_rows, reference, "pearson_r")
    )
    return report


def _ranked_contrast_scores(scores: dict[str, float]) -> list[dict]:
    ranked = sorted(scores.items(), key=lambda item: item[1])
    return [
        {"contrast_id": contrast_id, "pearson_r": value}
        for contrast_id, value in ranked
    ]


def evaluate_criteria(report: dict) -> dict:
    """Apply the Dice, pairwise, and specificity criteria fixed before training.

    Args:
        report (dict): Aggregation payload without the criteria block.

    Returns:
        dict: Each claim with ``met`` and the numbers it used.
    """
    reference = report["reference_model"]
    n_seeds = report["n_seeds"]
    our_dice = report["metrics"][reference]["mean_dice_auc_all"]
    text2brain_dice = report["metrics"].get(TEXT2BRAIN_MODEL, {}).get("mean_dice_auc_all")
    dice_wins = (
        report["seed_wins"].get(TEXT2BRAIN_MODEL, {}).get("mean_dice_auc_all", {}).get("wins")
    )
    dice_holm = (
        report["paired_tests"]
        .get("dice_auc", {})
        .get(TEXT2BRAIN_MODEL, {})
        .get("wilcoxon_p_holm")
    )
    dice_ready = (
        n_seeds == N_SEEDS_REQUIRED
        and our_dice is not None
        and text2brain_dice is not None
        and dice_wins is not None
        and dice_holm is not None
    )
    dice_met = bool(
        dice_ready
        and our_dice["mean"] > text2brain_dice["mean"]
        and dice_wins >= DICE_WINS_REQUIRED
        and dice_holm < 0.05
    )

    pairwise = report.get("pairwise_bootstrap", {}).get(TEXT2BRAIN_MODEL)
    pairwise_met = bool(
        pairwise is not None
        and pairwise["ci_low"] <= 0.0 <= pairwise["ci_high"]
        and pairwise["ci_low"] > PAIRWISE_FLOOR
    )
    if pairwise is None:
        pairwise_reading = "not_computed"
    elif pairwise["ci_high"] < 0.0:
        pairwise_reading = "text2brain_still_better"
    elif pairwise_met:
        pairwise_reading = "closed_the_gap"
    else:
        pairwise_reading = "not_met"

    between = report["metrics"][reference].get("mean_between_query_corr")
    specificity_met = bool(
        between is not None and between["mean"] < BETWEEN_QUERY_CEILING
    )
    return {
        "dice_beats_text2brain": {
            "met": dice_met,
            "n_seeds": n_seeds,
            "our_mean_dice": None if our_dice is None else our_dice["mean"],
            "text2brain_mean_dice": None if text2brain_dice is None else text2brain_dice["mean"],
            "seeds_won": dice_wins,
            "wilcoxon_p_holm": dice_holm,
        },
        "pairwise_closed_gap_with_text2brain": {
            "met": pairwise_met,
            "reading": pairwise_reading,
            "interval": pairwise,
        },
        "between_query_correlation_below_0_70": {
            "met": specificity_met,
            "mean": None if between is None else between["mean"],
        },
    }


def _load_prediction_stack(
    contrast_ids: list[str],
    path_for_contrast,
) -> np.ndarray | None:
    """Load one model's maps in registry order.

    Args:
        contrast_ids (list[str]): Contrasts that have HCP targets.
        path_for_contrast: Callable from contrast id to a NIfTI path.

    Returns:
        np.ndarray | None: Stacked maps, or ``None`` when any file is missing.
    """
    import nibabel as nib

    volumes = []
    for contrast_id in contrast_ids:
        path = path_for_contrast(contrast_id)
        if not path.is_file():
            return None
        volumes.append(np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float64))
    if not volumes:
        return None
    return np.stack(volumes)


def _load_cached_baseline_matrices(
    repo_root: Path,
    entries,
    contrast_ids: list[str],
    target_stack: np.ndarray,
    brain_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Load Text2Brain and NeuroQuery maps from the shared prediction cache.

    Args:
        repo_root (Path): Repository root.
        entries: Contrast registry rows with ``contrast_id`` and ``query_text``.
        contrast_ids (list[str]): Contrasts that have HCP targets.
        target_stack (np.ndarray): HCP targets in ``contrast_ids`` order.
        brain_mask (np.ndarray): Evaluation brain mask.

    Returns:
        dict[str, np.ndarray]: Correlation matrix for each baseline with a full cache.
    """
    from src.benchmark.run import baseline_map_path, baseline_prediction_cache_dir

    query_by_contrast = {
        entry.contrast_id: entry.query_text
        for entry in entries
        if entry.contrast_id in contrast_ids
    }
    cache_dir = baseline_prediction_cache_dir(repo_root)
    matrices = {}
    for model_name in (TEXT2BRAIN_MODEL, NEUROQUERY_MODEL):
        def cached_map_path(contrast_id: str, model_name: str = model_name) -> Path:
            return baseline_map_path(
                cache_dir,
                model_name,
                contrast_id,
                query_by_contrast[contrast_id],
            )

        prediction_stack = _load_prediction_stack(contrast_ids, cached_map_path)
        if prediction_stack is None:
            continue
        matrices[model_name] = correlation_matrix(
            prediction_stack, target_stack, brain_mask
        )
    return matrices


def _load_similarity_matrices(
    seed_dirs: list[Path],
    repo_root: Path,
    brain_mask_path: Path,
    registry_path: Path,
) -> dict[str, np.ndarray]:
    from src.benchmark.io import load_contrast_registry, load_hcp_maps
    from src.benchmark.space import cropped_reference_image, load_brain_mask

    entries = load_contrast_registry(registry_path)
    brain_mask = load_brain_mask(brain_mask_path)
    targets = load_hcp_maps(entries, repo_root, cropped_reference_image())
    contrast_ids = [entry.contrast_id for entry in entries if entry.contrast_id in targets]
    target_stack = np.stack([targets[contrast_id] for contrast_id in contrast_ids])
    cached_baseline_models = {TEXT2BRAIN_MODEL, NEUROQUERY_MODEL}
    matrices: dict[str, list[np.ndarray]] = {}
    for seed_dir in seed_dirs:
        prediction_root = seed_dir / "predictions"
        if not prediction_root.is_dir():
            continue
        for model_dir in sorted(prediction_root.iterdir()):
            if model_dir.name in cached_baseline_models:
                continue
            def seed_map_path(contrast_id: str, model_dir: Path = model_dir) -> Path:
                return model_dir / f"{contrast_id}.nii.gz"

            prediction_stack = _load_prediction_stack(contrast_ids, seed_map_path)
            if prediction_stack is None:
                continue
            matrices.setdefault(model_dir.name, []).append(
                correlation_matrix(prediction_stack, target_stack, brain_mask)
            )
    averaged = {
        model: np.mean(np.stack(items), axis=0) for model, items in matrices.items()
    }
    averaged.update(
        _load_cached_baseline_matrices(
            repo_root, entries, contrast_ids, target_stack, brain_mask
        )
    )
    return averaged


def _brain_mask_path(repo_root: Path, experiment: str, override: str | None) -> Path | None:
    if override:
        path = Path(override)
        return path if path.is_absolute() else repo_root / path
    for config_path in sorted((repo_root / "outputs" / "text2brain" / experiment).glob(
        "seed*/train_config.json"
    )):
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        mask = payload.get("brain_mask_path")
        if mask:
            return repo_root / mask
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--benchmark-root", default=None)
    parser.add_argument("--brain-mask", default=None)
    parser.add_argument(
        "--registry",
        default="data/external/benchmark/hcp_ibc_contrast_registry.json",
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    benchmark_root = (
        Path(args.benchmark_root)
        if args.benchmark_root
        else repo_root / "outputs" / "external_benchmark" / args.experiment
    )
    if not benchmark_root.is_absolute():
        benchmark_root = repo_root / benchmark_root
    directories = seed_directories(benchmark_root)
    if not directories:
        raise SystemExit(f"No seed summaries in {benchmark_root}")
    summaries = [
        json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        for directory in directories
    ]
    score_rows = [
        read_score_rows(directory / "per_contrast_scores.csv") for directory in directories
    ]
    similarity = None
    mask_path = _brain_mask_path(repo_root, args.experiment, args.brain_mask)
    registry_path = Path(args.registry)
    if not registry_path.is_absolute():
        registry_path = repo_root / registry_path
    if mask_path is not None and mask_path.is_file() and registry_path.is_file():
        similarity = _load_similarity_matrices(
            directories, repo_root, mask_path, registry_path
        )
    report = aggregate_seed_results(
        summaries,
        score_rows,
        similarity,
        n_bootstrap=args.n_bootstrap,
        rng=np.random.default_rng(args.bootstrap_seed),
    )
    report["seeds"] = [directory.name for directory in directories]
    output_path = benchmark_root / "seed_summary.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_table(report)
    print(f"Wrote {output_path}")
    return 0


def _print_table(report: dict) -> None:
    reference = report["reference_model"]
    print(f"seeds={report['n_seeds']} reference={reference}")
    header = f"{'metric':<28} {'ours':>18}"
    baselines = [model for model in report["metrics"] if model != reference]
    header += "".join(f" {model[:12]:>12}" for model in baselines)
    print(header)
    for metric in SUMMARY_METRICS:
        ours = report["metrics"][reference].get(metric)
        ours_text = "—" if ours is None else f"{ours['mean']:.4f}±{ours['std']:.4f}"
        line = f"{metric:<28} {ours_text:>18}"
        for model in baselines:
            value = report["metrics"][model].get(metric)
            rendered = "—" if value is None else f"{value['mean']:.4f}"
            line += f" {rendered:>12}"
        print(line)
    for name, criterion in report["criteria"].items():
        print(f"{name}: {'met' if criterion['met'] else 'not met'}")


if __name__ == "__main__":
    raise SystemExit(main())
