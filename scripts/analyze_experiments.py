#!/usr/bin/env python3
"""Evaluate saved Text2Brain checkpoints and rebuild analysis reports."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import BertTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.config import load_train_config
from src.training.datamodule import (
    SPLITS,
    Text2BrainDataModule,
    prepare_evaluation_text,
    tokenize_experiment_rows,
)
from src.training.experiments import load_experiment_registry, select_experiment_names
from src.training.reporting import (
    artifact_path,
    correlation_plot_title,
    migrate_saved_analysis,
    rebuild_correlation_summaries,
    write_per_sample_correlations,
)
from src.training.utilities import (
    SplitPredictionRange,
    checkpoint_output_dir,
    find_latest_metrics_csv,
    find_named_checkpoint,
    load_experiment_metrics,
    load_trained_module,
    plot_correlation_by_peak_count,
    plot_correlation_distribution,
    plot_learning_curves,
    resolve_experiment_run_dir,
    score_split_with_validity,
    summarize_correlations,
    write_prediction_range_table,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze saved Text2Brain experiment runs."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        default=None,
        help="Experiment overlays JSON (default: configs/experiments_text2brain.json).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated experiment names to analyze.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated splits. Defaults to train,test for original text and val,test for text controls.",
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="best-corr",
        help="Comma-separated checkpoints to score: best-corr, last.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed of the saved run.")
    parser.add_argument("--text-mode", choices=("original", "shuffled", "title-only"), default="original")
    parser.add_argument("--shuffle-seed", type=int, default=42, help="Seed for the in-split text permutation.")
    archive = parser.add_mutually_exclusive_group()
    archive.add_argument("--summary-only", action="store_true", help="Rebuild CSVs from saved JSON summaries.")
    archive.add_argument(
        "--migrate-analysis", action="store_true",
        help="Flatten legacy analysis folders, label saved plots, and rebuild the CSVs.",
    )
    return parser


def score_and_write_split(
    module,
    dataloader,
    rows: list[dict],
    *,
    run_dir: Path,
    checkpoint_path: Path,
    checkpoint: str,
    split: str,
    args: argparse.Namespace,
    device: torch.device,
) -> SplitPredictionRange:
    experiment = run_dir.parent.name
    scores, validity, prediction_range = score_split_with_validity(
        module, dataloader, experiment_name=experiment, split=split, device=device
    )
    if len(rows) != len(scores):
        raise ValueError(f"Expected {len(rows)} scores for {split}, got {len(scores)}.")

    directory = checkpoint_output_dir(run_dir, "best-corr" if checkpoint == "best" else "last")
    if args.text_mode != "original":
        directory = directory / "diagnostics" / args.text_mode
        if args.text_mode == "shuffled":
            directory = directory / f"seed{args.shuffle_seed}"
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize_correlations(scores, experiment_name=experiment, split=split)
    plot_experiment = experiment if args.text_mode == "original" else f"{experiment} ({args.text_mode})"
    with TemporaryDirectory(dir=directory) as temp_dir:
        staged = Path(temp_dir)
        if split in ("val", "test"):
            write_per_sample_correlations(
                artifact_path(staged, split, "per_sample_correlations.csv", checkpoint),
                experiment=experiment,
                seed=args.seed,
                checkpoint=checkpoint,
                checkpoint_file=checkpoint_path.name,
                split=split,
                text_mode=args.text_mode,
                shuffle_seed=args.shuffle_seed,
                rows=rows,
                correlations=scores,
                validity=validity,
            )
        np.save(artifact_path(staged, split, "correlations.npy", checkpoint), scores)
        figure = plot_correlation_distribution(
            scores,
            title=correlation_plot_title(plot_experiment, split, checkpoint),
            output_path=artifact_path(staged, split, "correlation_distribution.png", checkpoint),
        )
        plt.close(figure)
        figure = plot_correlation_by_peak_count(
            scores,
            np.asarray([row["n_peaks_in_grid"] for row in rows], dtype=np.int64),
            title=correlation_plot_title(plot_experiment, split, checkpoint, by_peak_count=True),
            output_path=artifact_path(staged, split, "correlation_by_peak_count.png", checkpoint),
        )
        plt.close(figure)
        summary_path = artifact_path(staged, split, "correlation_summary.json", checkpoint)
        summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        for file in sorted(staged.iterdir(), key=lambda path: path == summary_path):
            file.replace(directory / file.name)
    logger.info(
        "%s seed%s %s %s %s: n=%s mean=%.4f undefined=%s pred=[%.4g, %.4g]",
        experiment, args.seed, checkpoint, split, args.text_mode,
        summary.n_samples, summary.mean, np.count_nonzero(~validity),
        prediction_range.min, prediction_range.max,
    )
    prediction_range.experiment_name = f"{experiment}/last" if checkpoint == "last" else experiment
    return prediction_range


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    results_root = repo_root / "outputs" / "text2brain"
    if args.summary_only or args.migrate_analysis:
        try:
            migrated = not args.migrate_analysis or migrate_saved_analysis(results_root)
            logger.info("Wrote %s", rebuild_correlation_summaries(results_root))
        except (OSError, ValueError) as error:
            logger.error("Analysis reports could not be rebuilt: %s", error)
            return 1
        return 0 if migrated else 1

    registry = load_experiment_registry(
        repo_root / (args.experiments or "configs/experiments_text2brain.json")
    )
    experiment_names = select_experiment_names(registry, args.only)
    original = args.text_mode == "original"
    split_arg = args.splits if args.splits is not None else ("train,test" if original else "val,test")
    splits = tuple(dict.fromkeys(name.strip() for name in split_arg.split(",") if name.strip()))
    if not splits or set(splits) - set(SPLITS):
        parser.error("--splits must contain one or more of train, val, and test.")
    if not original and "train" in splits:
        parser.error("Shuffled and title-only evaluation support validation and test only.")
    checkpoint_names = list(dict.fromkeys(
        name.strip() for name in args.checkpoints.split(",") if name.strip()
    ))
    if not checkpoint_names or set(checkpoint_names) - {"best-corr", "last"}:
        parser.error("--checkpoints must contain best-corr, last, or both.")
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info("Analyzing %s experiment(s) on %s", len(experiment_names), device)
    prediction_rows = []
    scoring_failed = False

    for experiment_name in experiment_names:
        run_dir = resolve_experiment_run_dir(repo_root, experiment_name, seed=args.seed)
        analysis_dir = run_dir / "analysis"
        logger.info("Experiment %s -> %s", experiment_name, run_dir)
        try:
            config = load_train_config(run_dir / "train_config.json")
            if original and any(
                (legacy_dir / f"{split}_correlation_summary.json").exists()
                for legacy_dir in (analysis_dir, analysis_dir / "last") for split in splits
            ):
                raise ValueError("Run --migrate-analysis before updating an archived original-input report.")
            if original:
                metrics_path = find_latest_metrics_csv(run_dir)
                if metrics_path is not None:
                    figure = plot_learning_curves(
                        load_experiment_metrics(metrics_path),
                        title=experiment_name,
                        config=config,
                        output_path=analysis_dir / "learning_curves.png",
                    )
                    plt.close(figure)
            datamodule = Text2BrainDataModule(config, repo_root)
            rows_for_split = datamodule.load_split_rows(splits)
            tokenizer = BertTokenizer.from_pretrained(config.pretrained_bert_dir)
            for split in splits:
                if not rows_for_split[split]:
                    raise ValueError(f"No joined rows in {split}.")
                rows = prepare_evaluation_text(
                    rows_for_split[split], split=split, text_mode=args.text_mode,
                    shuffle_seed=args.shuffle_seed,
                )
                tokenize_experiment_rows(rows, tokenizer)
                rows_for_split[split] = rows
        except (OSError, ValueError) as error:
            logger.error("Could not prepare %s: %s", experiment_name, error)
            scoring_failed = True
            continue

        for checkpoint_name in checkpoint_names:
            module = None
            try:
                checkpoint_path = find_named_checkpoint(run_dir, checkpoint_name)
                if checkpoint_path is None:
                    raise ValueError(f"No {checkpoint_name} checkpoint in {run_dir}.")
                module = load_trained_module(checkpoint_path, run_dir, repo_root)
                checkpoint = "best" if checkpoint_name == "best-corr" else "last"
                for split in splits:
                    rows = rows_for_split[split]
                    dataloader = datamodule._dataloader(rows, shuffle=False)
                    prediction_rows.append(score_and_write_split(
                        module, dataloader, rows, run_dir=run_dir, checkpoint_path=checkpoint_path,
                        checkpoint=checkpoint, split=split, args=args, device=device,
                    ))
            except (OSError, ValueError, RuntimeError) as error:
                logger.error("Could not score %s %s: %s", experiment_name, checkpoint_name, error)
                scoring_failed = True
            finally:
                del module
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if original:
        try:
            logger.info("Wrote %s", rebuild_correlation_summaries(results_root))
            if prediction_rows:
                logger.info("Wrote %s", write_prediction_range_table(prediction_rows, results_root))
        except (OSError, ValueError) as error:
            logger.error("Could not rebuild the summary CSVs: %s", error)
            scoring_failed = True
    if scoring_failed:
        logger.error("Exiting with status 1 because scoring did not finish.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
