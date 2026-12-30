"""Report seed-averaged paired significance for the saved long HCP benchmark."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import stdev
import sys
from textwrap import fill

import numpy as np
from scipy import stats

BASELINES = {
    "text2brain": "Text2Brain",
    "neuroquery": "NeuroQuery",
    "neurosynth": "Neurosynth",
    "mean_train_map": "Mean training map",
}
METRICS = {"dice_auc": "Dice AUC", "target_pearson": "Pearson r"}
REFERENCE = "exp2brain"
SEEDS = tuple(range(42, 47))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_difference(ours, baseline):
    differences = np.asarray([ours[key] - baseline[key] for key in sorted(ours.keys() & baseline.keys())])
    mean = float(differences.mean())
    half_width = float(stats.t.ppf(0.975, len(differences) - 1) * stats.sem(differences))
    return {"mean_difference": mean, "ci95_low": mean - half_width, "ci95_high": mean + half_width}


def plot_reliable_long_prompts(scores, reliability, prompts, seed_sd, output_path, *, dpi=300):
    import matplotlib.pyplot as plt
    from src.benchmark.report import _BOXPLOT_COLORS

    ordered = sorted((row for row in reliability if row.reliable), key=lambda row: -row.dice_auc)
    series = {"ibc": "IBC–HCP agreement", REFERENCE: "Exp2Brain (mean ± 1 SD)", **BASELINES}
    positions = np.arange(len(ordered))
    bar_width = 0.112
    figure, (left, right) = plt.subplots(
        ncols=2, sharey=True, figsize=(11.8, 1.06 * len(ordered) + 1.23),
        gridspec_kw={"width_ratios": (1.20, 1.0), "wspace": 0.018},
    )
    figure.subplots_adjust(left=0.03, right=0.97, bottom=0.05, top=0.88)
    figure.suptitle(f"Dice AUC on {len(ordered)} reliable HCP contrasts", fontsize=18, y=0.988)
    left.set_title("Exact long descriptions used for inference", loc="left", fontsize=14, pad=7)
    left.set_axis_off()
    for position, row in zip(positions, ordered, strict=True):
        left.text(
            0, position, fill(prompts[row.contrast_id], width=58, break_long_words=False,
                              break_on_hyphens=False),
            transform=left.get_yaxis_transform(), va="center", fontsize=12.8, linespacing=1.12,
        )
    for index, (model, name) in enumerate(series.items()):
        color = "#9e9e9e" if model == "ibc" else _BOXPLOT_COLORS[model]
        values = [row.dice_auc if model == "ibc" else scores[model][row.contrast_id] for row in ordered]
        errors = [seed_sd[row.contrast_id] for row in ordered] if model == REFERENCE else None
        right.barh(
            positions + (index - (len(series) - 1) / 2) * bar_width, values, height=bar_width,
            color=color, label=name, xerr=errors,
            error_kw={"elinewidth": 0.8, "capsize": 1.8, "ecolor": "#272727"},
        )
    for y in positions[:-1] + 0.5:
        right.axhline(y, color="#e8e8e8", linewidth=0.65)
    right.set_ylim(len(ordered) - 0.5, -0.5)
    right.set_yticks([])
    right.set_xlim(left=0)
    right.set_xlabel("Dice AUC", fontsize=16)
    right.tick_params(axis="x", labelsize=13)
    right.set_axisbelow(True)
    right.grid(axis="x", color="#e4e4e4", linewidth=0.7)
    right.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = right.get_legend_handles_labels()
    figure.legend(
        handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
        ncols=len(series), frameon=False, fontsize=11.5,
        title="Exp2Brain v6 seeds 42–46",
        title_fontsize=12,
    )
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo_root.resolve()))
    from scripts.aggregate_benchmark_seeds import (
        average_contrast_scores, holm_adjust, paired_contrast_test, read_score_rows,
    )
    from src.benchmark.report import plot_dice_auc_distribution
    from src.benchmark.schemas import PerContrastScore, ReliabilityRow

    directory = args.benchmark_dir
    output = args.output_dir or directory
    output.mkdir(parents=True, exist_ok=True)
    reliability = [
        ReliabilityRow(**row)
        for row in read_score_rows(directory / "reliability_from_original_benchmark.csv")
    ]
    reliable = {row.contrast_id for row in reliability if row.reliable}
    long_rows = read_score_rows(directory / "per_contrast_scores.csv")
    prompts = {}
    for row in long_rows:
        prompt = prompts.setdefault(row["contrast_id"], row["query_text"])
        if row["prompt_style"] != "long" or not prompt or row["query_text"] != prompt:
            raise ValueError(f"Expected one consistent long prompt for {row['contrast_id']}")
    short_rows = [
        row for row in read_score_rows(directory / "short_and_long_per_contrast.csv")
        if row["prompt_style"] == "short" and row["model"] == REFERENCE
    ]

    seed_rows = [[row for row in long_rows if row["seed"] == str(seed)] for seed in SEEDS]
    contrast_ids = {row["contrast_id"] for row in long_rows}
    for rows in seed_rows:
        if len(rows) != len(contrast_ids) or {row["contrast_id"] for row in rows} != contrast_ids:
            raise ValueError("Each seed must have one Exp2Brain result per long HCP contrast")

    comparisons = []
    prompt_comparisons = []
    for metric in METRICS:
        long_scores = {
            model: average_contrast_scores([long_rows], model, metric)
            for model in (REFERENCE, *BASELINES)
        }
        short_scores = average_contrast_scores([short_rows], REFERENCE, metric)
        for subset, keep in (("all", contrast_ids), ("reliable", reliable)):
            ours = {key: value for key, value in long_scores[REFERENCE].items() if key in keep}
            prompt_comparisons.append({
                "subset": subset, "metric": metric,
                **paired_contrast_test(ours, short_scores), **mean_difference(ours, short_scores),
            })
            family = []
            for baseline in BASELINES:
                selected = {key: value for key, value in long_scores[baseline].items() if key in keep}
                family.append({
                    "subset": subset, "metric": metric, "baseline": baseline,
                    **paired_contrast_test(ours, selected), **mean_difference(ours, selected),
                })
            for row, adjusted in zip(family, holm_adjust([row["wilcoxon_p"] for row in family]), strict=True):
                row["wilcoxon_p_holm"] = adjusted
            comparisons.extend(family)

    write_csv(output / "paired_baseline_tests.csv", comparisons)
    write_csv(output / "paired_long_vs_short_exp2brain.csv", prompt_comparisons)

    dice_scores = {
        model: average_contrast_scores([long_rows], model, "dice_auc")
        for model in (REFERENCE, *BASELINES)
    }
    dice_by_seed = [average_contrast_scores([rows], REFERENCE, "dice_auc") for rows in seed_rows]
    sd = {key: stdev(scores[key] for scores in dice_by_seed) for key in contrast_ids}
    display = [
        PerContrastScore(contrast_id=key, query_text=prompts[key], model=model, dice_auc=value)
        for model, scores in dice_scores.items() for key, value in sorted(scores.items())
    ]
    p_values = {
        row["baseline"]: {"p": row["t_p"], "n": row["n"]}
        for row in comparisons if row["subset"] == "all" and row["metric"] == "dice_auc"
    }
    seed_label = "Long descriptions · Exp2Brain v6 seeds 42–46"
    plot_dice_auc_distribution(
        display, p_values, REFERENCE, output / "dice_auc_paired_t_test_five_seeds.png",
        seed_label=seed_label,
    )
    plot_reliable_long_prompts(
        dice_scores, reliability, prompts, sd, output / "dice_auc_barplot_reliable_five_seeds.png",
    )

    report = [
        "# Long HCP descriptions and paired significance",
        "",
        "Exp2Brain v6 uses the five saved best-corr checkpoints for seeds 42–46. Each contrast "
        "contributes one Exp2Brain score averaged across seeds and one score per baseline. Tests "
        "pair scores by HCP contrast ID. The reliable subset is the intersection with the "
        "original benchmark's 21 reliable contrasts. All four baselines produced maps for all "
        "27 long queries.",
        "",
        "The figure annotations are unadjusted, two-sided paired-sample *t*-test *p*-values, "
        "using the same protocol as the short-description figure. The intervals are two-sided "
        "95% paired *t* confidence intervals. Holm-adjusted Wilcoxon values appear separately "
        "for the four baselines within each metric and subset. Differences are Exp2Brain minus "
        "baseline. The long-prompt analysis is exploratory.",
        "",
    ]
    for subset, title in (("all", f"All {len(contrast_ids)} contrasts"),
                          ("reliable", f"{len(reliable)} reliable contrasts")):
        report.extend([
            f"## {title}", "",
            "| Metric | Baseline | Pairs | Mean difference | 95% CI | Paired *t* | Paired *t*-test *p* | Holm Wilcoxon *p* |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in comparisons:
            if row["subset"] != subset:
                continue
            report.append(
                f"| {METRICS[row['metric']]} | {BASELINES[row['baseline']]} | {row['n']} "
                f"| {row['mean_difference']:+.5f} | [{row['ci95_low']:+.5f}, {row['ci95_high']:+.5f}] "
                f"| {row['t']:.2f} | {row['t_p']:.5g} | {row['wilcoxon_p_holm']:.5g} |"
            )
        report.append("")
    report.extend([
        "## Exp2Brain long versus short on the same targets", "",
        "| Subset | Metric | Pairs | Long − short | 95% CI | Paired *t*-test *p* |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in prompt_comparisons:
        report.append(
            f"| {row['subset'].title()} | {METRICS[row['metric']]} | {row['n']} "
            f"| {row['mean_difference']:+.5f} | [{row['ci95_low']:+.5f}, {row['ci95_high']:+.5f}] "
            f"| {row['t_p']:.5g} |"
        )
    report.extend([
        "",
        "The prompt-style comparison changes both wording and task detail.",
        "",
        "[Paired t-test boxplot](dice_auc_paired_t_test_five_seeds.png) · "
        "[Reliable-subset figure](dice_auc_barplot_reliable_five_seeds.png) · "
        "[Baseline tests CSV](paired_baseline_tests.csv) · "
        "[Long versus short tests CSV](paired_long_vs_short_exp2brain.csv)",
    ])
    (output / "SIGNIFICANCE.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
