#!/usr/bin/env python3
"""Summarize v6 paper-split cross-validation scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REFERENCE_MODEL = "exp2brain"
DEFAULT_SPLIT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_TRAINING_SEED = 42
BASELINE_EXPERIMENT = "v6_relaxed_more_papers"
HCP_METRICS = (
    "mean_dice_auc_all",
    "mean_dice_auc_reliable",
    "mean_pearson_all",
    "mean_pearson_reliable",
    "pairwise_accuracy",
    "mean_between_query_corr",
)


def experiment_name_for_split(split_seed: int) -> str:
    """Return the registry name for one paper split.

    Args:
        split_seed (int): Split seed. Seed 42 is the original v6 export.

    Returns:
        str: Experiment name used under ``outputs/text2brain``.
    """
    if split_seed == 42:
        return BASELINE_EXPERIMENT
    return f"{BASELINE_EXPERIMENT}_split{split_seed}"


def metric_spread(values: list[float]) -> dict:
    """Mean, sample SD, min, and max for one metric across splits.

    Args:
        values (list[float]): One value per split.

    Returns:
        dict: Spread summary.
    """
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "n": int(array.size),
        "values": [float(value) for value in array],
    }


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_split_result(
    repo_root: Path,
    split_seed: int,
    *,
    training_seed: int,
) -> dict:
    """Load in-distribution and HCP scores for one paper split.

    Args:
        repo_root (Path): Repository root.
        split_seed (int): Paper-split seed.
        training_seed (int): Training seed folder name.

    Returns:
        dict: Per-split scores used by the aggregate report.
    """
    experiment_name = experiment_name_for_split(split_seed)
    analysis_dir = (
        repo_root
        / "outputs"
        / "text2brain"
        / experiment_name
        / f"seed{training_seed}"
        / "analysis"
    )
    val_summary = _read_json(analysis_dir / "val_correlation_summary_best-corr.json")
    test_summary = _read_json(analysis_dir / "test_correlation_summary_best-corr.json")
    hcp_summary = _read_json(
        repo_root
        / "outputs"
        / "external_benchmark"
        / experiment_name
        / f"seed{training_seed}"
        / "summary.json"
    )
    hcp_model = hcp_summary["models"][REFERENCE_MODEL]
    result = {
        "split_seed": split_seed,
        "experiment_name": experiment_name,
        "training_seed": training_seed,
        "val_pearson": float(val_summary["mean"]),
        "val_n_samples": int(val_summary["n_samples"]),
        "test_pearson": float(test_summary["mean"]),
        "test_n_samples": int(test_summary["n_samples"]),
    }
    for metric in HCP_METRICS:
        result[metric] = float(hcp_model[metric])
    return result


def aggregate_cv_splits(
    repo_root: Path | str,
    *,
    split_seeds: list[int] | None = None,
    training_seed: int = DEFAULT_TRAINING_SEED,
) -> dict:
    """Collect per-split scores and the spread across paper splits.

    Args:
        repo_root (Path | str): Repository root.
        split_seeds (list[int] | None): Split seeds to include. Default: 42-46.
        training_seed (int): Training seed shared by every split run.

    Returns:
        dict: Per-split rows plus mean/SD/min/max summaries.
    """
    repo_root = Path(repo_root)
    split_seeds = list(split_seeds or DEFAULT_SPLIT_SEEDS)
    splits = [
        load_split_result(repo_root, split_seed, training_seed=training_seed)
        for split_seed in split_seeds
    ]
    metrics = {
        "val_pearson": metric_spread([row["val_pearson"] for row in splits]),
        "test_pearson": metric_spread([row["test_pearson"] for row in splits]),
    }
    for metric in HCP_METRICS:
        metrics[metric] = metric_spread([row[metric] for row in splits])
    return {
        "n_splits": len(splits),
        "training_seed": training_seed,
        "split_seeds": split_seeds,
        "splits": splits,
        "metrics": metrics,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--split-seeds",
        default="42,43,44,45,46",
        help="Comma-separated paper-split seeds.",
    )
    parser.add_argument("--training-seed", type=int, default=DEFAULT_TRAINING_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Report path. Default: "
            "outputs/external_benchmark/v6_relaxed_more_papers_cv/split_summary.json"
        ),
    )
    return parser


def parse_split_seeds(seeds_text: str) -> list[int]:
    seeds = [int(part.strip()) for part in seeds_text.split(",") if part.strip()]
    if not seeds:
        raise ValueError("Need at least one split seed.")
    return seeds


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    report = aggregate_cv_splits(
        repo_root,
        split_seeds=parse_split_seeds(args.split_seeds),
        training_seed=args.training_seed,
    )
    output_path = args.output
    if output_path is None:
        output_path = (
            repo_root
            / "outputs"
            / "external_benchmark"
            / "v6_relaxed_more_papers_cv"
            / "split_summary.json"
        )
    elif not output_path.is_absolute():
        output_path = repo_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"splits={report['n_splits']} training_seed={report['training_seed']}")
    for metric, spread in report["metrics"].items():
        print(f"{metric}: {spread['mean']:.4f}±{spread['std']:.4f}")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
