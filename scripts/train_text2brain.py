#!/usr/bin/env python3
"""Train Text2Brain with a seeded Lightning run."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inventory import write_jsonl
from src.training.config import (
    TrainConfig,
    experiment_run_dir,
    find_latest_epoch_checkpoint,
    load_train_config,
    resolve_resume_checkpoint,
)
from src.training.datamodule import (
    Text2BrainDataModule,
    train_subset_manifest_records,
    write_training_text_pool,
)
from src.training.lightning_module import Text2BrainLightningModule
from src.training.utilities import (
    assert_saved_epoch_matches_log,
    count_peak_bins,
    find_latest_metrics_csv,
    load_experiment_metrics,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Text2Brain with Lightning.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="TrainConfig JSON (default: configs/train_text2brain.json).",
    )
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=None,
        help=(
            "Checkpoint to resume from. Default: the highest "
            "<run>/checkpoints/last-epoch=*.ckpt when one exists."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not auto-resume from a last-epoch checkpoint.",
    )
    return parser


def build_callbacks(config: TrainConfig, checkpoint_dir: Path) -> list:
    """Save the best validation checkpoints and, unless disabled, stop early.

    Args:
        config (TrainConfig): Run hyperparameters.
        checkpoint_dir (Path): Directory for ``best-mse``, ``best-corr``, and
            ``last-epoch``.

    Returns:
        list: Lightning callbacks for this run.
    """
    mse_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-mse-epoch={epoch}-val_mse={val/mse:.4f}",
        auto_insert_metric_name=False,
        monitor="val/mse",
        mode="min",
        save_top_k=1,
        save_last=False,
        enable_version_counter=False,
    )
    corr_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-corr-epoch={epoch}-val_corr={val/corr:.4f}",
        auto_insert_metric_name=False,
        monitor="val/corr",
        mode="max",
        save_top_k=1,
        save_last=False,
        enable_version_counter=False,
    )
    latest_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="last-epoch={epoch:03d}",
        auto_insert_metric_name=False,
        monitor=None,
        save_top_k=1,
        save_last=False,
        enable_version_counter=False,
    )
    callbacks = [mse_checkpoint, corr_checkpoint, latest_checkpoint]
    if not config.disable_early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor="val/loss",
                mode="min",
                patience=config.early_stopping_patience,
            )
        )
    return callbacks


def write_train_subset_manifest(datamodule: Text2BrainDataModule, run_dir: Path) -> None:
    """Write the selected training rows and log how many peaks each bin has.

    Args:
        datamodule (Text2BrainDataModule): Module whose ``setup`` already ran.
        run_dir (Path): Experiment directory that receives ``train_subset.jsonl``.
    """
    manifest_path = run_dir / "train_subset.jsonl"
    write_jsonl(train_subset_manifest_records(datamodule.train_rows), manifest_path)
    bin_counts = count_peak_bins(
        [int(row.get("n_peaks_in_grid") or 0) for row in datamodule.train_rows]
    )
    bin_text = ", ".join(f"{label}={count}" for label, count in bin_counts)
    logging.info(
        "Train subset has %s rows. Peak bins: %s",
        len(datamodule.train_rows),
        bin_text or "(empty)",
    )
    logging.info("Wrote %s", manifest_path)


def verify_final_checkpoint(run_dir: Path, checkpoint_dir: Path) -> None:
    """Require the saved final checkpoint to be the last logged epoch.

    Args:
        run_dir (Path): Experiment directory that holds the metrics log.
        checkpoint_dir (Path): Directory that holds ``last-epoch=*.ckpt``.

    Raises:
        RuntimeError: The final checkpoint is missing or its epoch does not
            match the end of the metrics log.
    """
    checkpoint_path = find_latest_epoch_checkpoint(checkpoint_dir)
    if checkpoint_path is None:
        raise RuntimeError(f"Training finished without a last-epoch checkpoint in {checkpoint_dir}.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_epoch = int(checkpoint["epoch"])
    metrics_path = find_latest_metrics_csv(run_dir)
    if metrics_path is None:
        raise RuntimeError(f"Training finished without a metrics log in {run_dir}.")
    logged_epoch = int(load_experiment_metrics(metrics_path)["epoch"].max())
    logging.info(
        "Saved checkpoint %s epoch %s; last logged epoch %s",
        checkpoint_path.name,
        saved_epoch,
        logged_epoch,
    )
    assert_saved_epoch_matches_log(saved_epoch, logged_epoch)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    config_path = args.config or (repo_root / "configs/train_text2brain.json")
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    config = load_train_config(config_path)

    seed_everything(config.seed, workers=True)

    run_dir = experiment_run_dir(
        repo_root, config.checkpoint_dir, config.experiment_name, config.seed
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_config.json").write_text(
        config.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    datamodule = Text2BrainDataModule(config, repo_root)
    datamodule.setup()
    write_training_text_pool(datamodule, run_dir)
    if config.train_subset_size is not None:
        write_train_subset_manifest(datamodule, run_dir)
    module = Text2BrainLightningModule(config, repo_root)
    checkpoint_dir = run_dir / "checkpoints"
    trainer = Trainer(
        default_root_dir=str(run_dir),
        max_epochs=config.epochs,
        logger=CSVLogger(save_dir=str(run_dir), name="logs"),
        callbacks=build_callbacks(config, checkpoint_dir),
        deterministic=True,
        accelerator="auto",
    )
    ckpt_path = resolve_resume_checkpoint(
        checkpoint_dir,
        args.ckpt_path,
        repo_root=repo_root,
        no_resume=args.no_resume,
    )
    if ckpt_path is not None:
        logging.info("Resuming training from %s", ckpt_path)
    trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)
    verify_final_checkpoint(run_dir, checkpoint_dir)


if __name__ == "__main__":
    main()
