#!/usr/bin/env python3
"""Plot learning curves and score train/test correlations for each experiment."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.config import load_train_config
from src.training.datamodule import Text2BrainDataModule
from src.training.experiments import load_experiment_registry, select_experiment_names
from src.training.utilities import (
    eval_dataloader_for_split,
    find_best_corr_checkpoint,
    find_latest_metrics_csv,
    load_experiment_metrics,
    load_trained_module,
    plot_correlation_distribution,
    plot_learning_curves,
    resolve_experiment_run_dir,
    score_split,
    summarize_correlations,
    write_experiment_summary_tables,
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
        default="train,test",
        help="Comma-separated splits to score (default: train,test).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    registry_path = args.experiments or (repo_root / "configs/experiments_text2brain.json")
    registry = load_experiment_registry(registry_path)
    experiment_names = select_experiment_names(registry, args.only)
    splits = [name.strip() for name in args.splits.split(",") if name.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info("Analyzing %s experiment(s) on %s", len(experiment_names), device)
    correlation_rows = []
    prediction_rows = []

    for experiment_name in experiment_names:
        run_dir = resolve_experiment_run_dir(repo_root, experiment_name)
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Experiment %s -> %s", experiment_name, run_dir)

        metrics_path = find_latest_metrics_csv(run_dir)
        if metrics_path is None:
            logger.warning("No metrics.csv for %s; skipping learning curves", experiment_name)
        else:
            metrics = load_experiment_metrics(metrics_path)
            figure = plot_learning_curves(
                metrics,
                title=experiment_name,
                output_path=analysis_dir / "learning_curves.png",
            )
            plt.close(figure)
            logger.info("Wrote %s", analysis_dir / "learning_curves.png")

        checkpoint_path = find_best_corr_checkpoint(run_dir)
        if checkpoint_path is None:
            logger.warning(
                "No best-corr checkpoint for %s; skipping predictions", experiment_name
            )
            continue

        if not (run_dir / "train_config.json").exists():
            logger.warning(
                "No train_config.json for %s; skipping predictions", experiment_name
            )
            continue
        config = load_train_config(run_dir / "train_config.json")
        datamodule = Text2BrainDataModule(config, repo_root)
        datamodule.setup()
        module = load_trained_module(checkpoint_path, run_dir, repo_root)
        for split_name in splits:
            try:
                dataloader = eval_dataloader_for_split(datamodule, split_name)
            except ValueError:
                logger.warning("Unknown split %s; skip", split_name)
                continue
            logger.info("Scoring %s %s", experiment_name, split_name)
            correlations, prediction_range = score_split(
                module,
                dataloader,
                experiment_name=experiment_name,
                split=split_name,
                device=device,
            )
            np.save(analysis_dir / f"{split_name}_correlations.npy", correlations)
            summary = summarize_correlations(
                correlations, experiment_name=experiment_name, split=split_name
            )
            (analysis_dir / f"{split_name}_correlation_summary.json").write_text(
                summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            figure = plot_correlation_distribution(
                correlations,
                title=f"{experiment_name} {split_name} Pearson r",
                output_path=analysis_dir / f"{split_name}_correlation_distribution.png",
            )
            plt.close(figure)
            correlation_rows.append(summary)
            prediction_rows.append(prediction_range)
            logger.info(
                "%s %s: n=%s mean=%.4f median=%.4f min=%.4f max=%.4f pred=[%.4g, %.4g]",
                experiment_name,
                split_name,
                summary.n_samples,
                summary.mean,
                summary.median,
                summary.min,
                summary.max,
                prediction_range.min,
                prediction_range.max,
            )
        del module
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_dir = repo_root / "outputs" / "text2brain"
    correlation_path, prediction_path = write_experiment_summary_tables(
        correlation_rows, prediction_rows, summary_dir
    )
    logger.info("Wrote %s", correlation_path)
    logger.info("Wrote %s", prediction_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
