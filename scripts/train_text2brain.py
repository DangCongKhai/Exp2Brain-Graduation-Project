#!/usr/bin/env python3
"""Train Text2Brain with a seeded Lightning run."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.config import (
    experiment_run_dir,
    load_train_config,
    resolve_resume_checkpoint,
)
from src.training.datamodule import Text2BrainDataModule
from src.training.lightning_module import Text2BrainLightningModule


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
            "Checkpoint to resume from. Default: <run>/checkpoints/last.ckpt "
            "when that file exists."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not auto-resume from last.ckpt.",
    )
    return parser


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
    module = Text2BrainLightningModule(config, repo_root)
    checkpoint_dir = run_dir / "checkpoints"
    mse_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-mse-epoch={epoch}-val_mse={val/mse:.4f}",
        auto_insert_metric_name=False,
        monitor="val/mse",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    corr_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-corr-epoch={epoch}-val_corr={val/corr:.4f}",
        auto_insert_metric_name=False,
        monitor="val/corr",
        mode="max",
        save_top_k=1,
    )
    early_stopping = EarlyStopping(
        monitor="val/loss",
        mode="min",
        patience=config.early_stopping_patience,
    )
    trainer = Trainer(
        default_root_dir=str(run_dir),
        max_epochs=config.epochs,
        logger=CSVLogger(save_dir=str(run_dir), name="logs"),
        callbacks=[mse_checkpoint, corr_checkpoint, early_stopping],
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


if __name__ == "__main__":
    main()
