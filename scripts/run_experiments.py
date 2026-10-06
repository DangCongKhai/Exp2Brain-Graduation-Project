#!/usr/bin/env python3
"""Train a subset of Text2Brain experiments, upload to Hugging Face, then self-terminate.

Requires HF_TOKEN and HF_REPO on the pod. Use --only to split the grid across machines.
Use --keep-alive to skip RunPod/Vast destroy (local debug).
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.config import experiment_run_dir
from src.training.experiments import (
    build_experiment_config,
    delete_checkpoints,
    destroy_this_instance,
    huggingface_settings,
    load_base_and_registry,
    select_experiment_names,
    stage_run_for_upload,
    start_background_upload,
    wait_for_upload,
    write_experiment_config,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run named Text2Brain experiments and upload finished runs."
    )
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
        help="Base TrainConfig JSON (default: configs/train_text2brain.json).",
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
        help="Comma-separated experiment names to run on this machine.",
    )
    parser.add_argument(
        "--keep-alive",
        action="store_true",
        help="Do not destroy the RunPod or Vast instance after the run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    base_config, registry = load_base_and_registry(
        repo_root, args.config, args.experiments
    )
    experiment_names = select_experiment_names(registry, args.only)
    token, hf_repo = huggingface_settings()
    can_upload = bool(token and hf_repo)
    if not can_upload:
        logger.warning(
            "HF_TOKEN or HF_REPO is missing. Skipping Hugging Face upload and "
            "keeping local checkpoints. The instance will not be destroyed."
        )

    previous_upload = None
    previous_run_dir: Path | None = None
    uploads_ok = can_upload
    training_ok = True
    train_script = repo_root / "scripts/train_text2brain.py"

    for experiment_name in experiment_names:
        if previous_upload is not None and previous_run_dir is not None:
            if wait_for_upload(previous_upload):
                delete_checkpoints(previous_run_dir)
            else:
                uploads_ok = False
                logger.error("Upload failed for %s; keeping checkpoints.", previous_run_dir)

        config = build_experiment_config(base_config, registry, experiment_name)
        config_path = repo_root / "outputs" / "experiment_configs" / f"{experiment_name}.json"
        write_experiment_config(config, config_path)
        logger.info("Training %s", experiment_name)
        completed = subprocess.run(
            [
                sys.executable,
                str(train_script),
                "--repo-root",
                str(repo_root),
                "--config",
                str(config_path),
                "--no-resume",
            ],
            check=False,
        )
        if completed.returncode != 0:
            logger.error("Training failed for %s", experiment_name)
            training_ok = False
            uploads_ok = False
            break

        run_dir = experiment_run_dir(
            repo_root, config.checkpoint_dir, config.experiment_name, config.seed
        )
        previous_run_dir = run_dir
        if can_upload:
            staging_dir = run_dir / "_hf_upload"
            stage_run_for_upload(run_dir, staging_dir)
            path_in_repo = f"{config.experiment_name}/seed{config.seed}"
            previous_upload = start_background_upload(
                staging_dir, hf_repo, path_in_repo, cwd=repo_root
            )
        else:
            previous_upload = None

    if previous_upload is not None and previous_run_dir is not None:
        if wait_for_upload(previous_upload):
            delete_checkpoints(previous_run_dir)
        else:
            uploads_ok = False
            logger.error("Upload failed for %s; keeping checkpoints.", previous_run_dir)

    destroy_this_instance(uploads_ok=uploads_ok, keep_alive=args.keep_alive)
    if not training_ok:
        return 1
    if can_upload and not uploads_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
