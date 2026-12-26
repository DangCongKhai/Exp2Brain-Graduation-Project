"""Cross-split summaries for the v6 paper-split runs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_cv_splits.py"
    spec = importlib.util.spec_from_file_location("aggregate_cv_splits", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_correlation(path: Path, *, experiment: str, split: str, mean: float, n_samples: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "experiment_name": experiment,
                "split": split,
                "n_samples": n_samples,
                "mean": mean,
                "median": mean,
                "min": mean,
                "max": mean,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_hcp_summary(path: Path, dice: float, pairwise: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "models": {
                    "exp2brain": {
                        "mean_dice_auc_all": dice,
                        "mean_dice_auc_reliable": dice + 0.01,
                        "mean_pearson_all": 0.20,
                        "mean_pearson_reliable": 0.22,
                        "pairwise_accuracy": pairwise,
                        "mean_between_query_corr": 0.60,
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_aggregate_cv_splits_reports_per_split_scores_and_spread(tmp_path: Path):
    aggregator = _load_script()
    experiments = {
        42: "v6_relaxed_more_papers",
        43: "v6_relaxed_more_papers_split43",
    }
    for split_seed, experiment in experiments.items():
        analysis = (
            tmp_path / "outputs" / "text2brain" / experiment / "seed42" / "analysis"
        )
        _write_correlation(
            analysis / "val_correlation_summary_best-corr.json",
            experiment=experiment,
            split="val",
            mean=0.07 + split_seed * 0.0001,
            n_samples=10,
        )
        _write_correlation(
            analysis / "test_correlation_summary_best-corr.json",
            experiment=experiment,
            split="test",
            mean=0.06 + split_seed * 0.0001,
            n_samples=8 + split_seed,
        )
        _write_hcp_summary(
            tmp_path
            / "outputs"
            / "external_benchmark"
            / experiment
            / "seed42"
            / "summary.json",
            dice=0.10 + split_seed * 0.001,
            pairwise=0.60,
        )

    report = aggregator.aggregate_cv_splits(
        tmp_path,
        split_seeds=[42, 43],
        training_seed=42,
    )

    assert report["n_splits"] == 2
    assert report["training_seed"] == 42
    first = report["splits"][0]
    assert first["split_seed"] == 42
    assert first["experiment_name"] == "v6_relaxed_more_papers"
    assert first["test_n_samples"] == 50
    assert first["test_pearson"] == 0.06 + 42 * 0.0001
    dice = report["metrics"]["mean_dice_auc_all"]
    assert dice["n"] == 2
    assert dice["min"] == 0.10 + 42 * 0.001
    assert dice["max"] == 0.10 + 43 * 0.001
    assert dice["mean"] == (dice["min"] + dice["max"]) / 2
    assert "criteria" not in report
