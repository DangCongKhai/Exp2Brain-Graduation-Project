"""Draw the seed-averaged HCP figures from archived benchmark tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import stdev

import numpy as np

from scripts.aggregate_benchmark_seeds import (
    average_contrast_scores,
    paired_contrast_test,
    read_score_rows,
)
from src.benchmark.report import plot_dice_auc_distribution, plot_reliable_dice
from src.benchmark.schemas import PerContrastScore, ReliabilityRow


def draw_figures(benchmark_dir: Path, output_dir: Path, label: str, *, paired_only: bool = False) -> None:
    """Use one observation per contrast and validate the archived p-values."""
    summary = json.loads((benchmark_dir / "seed_summary.json").read_text(encoding="utf-8"))
    seeds = summary["seeds"]
    if seeds != [f"seed{seed}" for seed in range(42, 47)]:
        raise ValueError(f"Expected archived seeds 42–46, got {seeds}")
    reference = summary["reference_model"]
    paths = [benchmark_dir / seed for seed in seeds]
    seed_rows = [read_score_rows(path / "per_contrast_scores.csv") for path in paths]
    reliability = read_score_rows(paths[0] / "reliability_by_contrast.csv")
    for path in paths[1:]:
        if read_score_rows(path / "reliability_by_contrast.csv") != reliability:
            raise ValueError(f"Reliability records differ in {path}")
    reliable = [ReliabilityRow.model_validate(row) for row in reliability]
    mean_scores = {
        model: average_contrast_scores(seed_rows, model, "dice_auc")
        for model in summary["metrics"]
    }

    ours_by_seed = [
        average_contrast_scores([rows], reference, "dice_auc") for rows in seed_rows
    ]
    ours = mean_scores[reference]
    if any(scores.keys() != ours.keys() for scores in ours_by_seed):
        raise ValueError("Every Exp2Brain seed must have the same eligible contrast IDs")
    seed_sd = {contrast: stdev(scores[contrast] for scores in ours_by_seed) for contrast in ours}
    query_by_id = {row["contrast_id"]: row["query_text"] for row in seed_rows[0]}
    display_scores = [
        PerContrastScore(contrast_id=contrast, query_text=query_by_id[contrast], model=model, dice_auc=mean)
        for model, scores in mean_scores.items()
        for contrast, mean in scores.items()
    ]

    paired = {}
    archived = summary["paired_tests"]["dice_auc"]
    tests = [paired_contrast_test(ours, mean_scores[model]) for model in archived]
    for (model, archived_row), test in zip(archived.items(), tests, strict=True):
        p = test["t_p"]
        archived_p = archived_row["t_p"]
        if (test["n"] != archived_row["n"] or p is None or archived_p is None
                or not np.isclose(p, archived_p, rtol=1e-12, atol=0.0)):
            raise ValueError(f"Contrast scores do not match the archived test for {model}")
        paired[model] = {"p": archived_p, "n": archived_row["n"]}

    for model in mean_scores.keys() - {reference}:
        first = average_contrast_scores([seed_rows[0]], model, "dice_auc")
        if any(average_contrast_scores([rows], model, "dice_auc") != first for rows in seed_rows[1:]):
            raise ValueError(f"Baseline {model} varies across seeds")

    seed_label = f"{label} · seeds 42–46"
    plot_dice_auc_distribution(
        display_scores, paired, reference, output_dir / "dice_auc_paired_t_test_five_seeds.png",
        seed_label=seed_label,
    )
    if not paired_only:
        plot_reliable_dice(
            display_scores, reliable, output_dir / "dice_auc_barplot_reliable_five_seeds.png",
            seed_label=seed_label, exp2brain_sd=seed_sd,
        )
    print(f"{label}: {len(ours)} HCP contrasts, {sum(row.reliable for row in reliable)} reliable")
    print(f"Paired results: {paired}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Default: benchmark directory")
    parser.add_argument("--label", required=True, help="Model version displayed in the figures")
    parser.add_argument("--paired-only", action="store_true", help="Draw only the paired t-test figure")
    args = parser.parse_args()
    draw_figures(
        args.benchmark_dir, args.output_dir or args.benchmark_dir, args.label,
        paired_only=args.paired_only,
    )


if __name__ == "__main__":
    main()

