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


def run_experiment_analysis(
    repo_root: Path,
    experiments_path: Path,
    experiment_name: str,
) -> int:
    """Score best-corr and last.ckpt for one finished run.

    Args:
        repo_root (Path): Repository root.
        experiments_path (Path): Registry that contains ``experiment_name``.
        experiment_name (str): Experiment that just finished training.

    Returns:
        int: Process exit code from ``analyze_experiments.py``.
    """
    analyze_script = repo_root / "scripts/analyze_experiments.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(analyze_script),
            "--repo-root",
            str(repo_root),
            "--experiments",
            str(experiments_path),
            "--only",
            experiment_name,
            "--splits",
            "train,val,test",
            "--checkpoints",
            "best-corr,last",
        ],
        check=False,
    )
    return completed.returncode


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
    logger.info("Starting experiment runner in %s", repo_root)
    logger.info("keep-alive=%s", args.keep_alive)
    experiments_path = args.experiments or (
        repo_root / "configs/experiments_text2brain.json"
    )
    if not experiments_path.is_absolute():
        experiments_path = repo_root / experiments_path
    base_config, registry = load_base_and_registry(
        repo_root, args.config, experiments_path
    )
    experiment_names = select_experiment_names(registry, args.only)
    logger.info(
        "Will run %s experiment(s): %s",
        len(experiment_names),
        ", ".join(experiment_names) or "(none)",
    )
    token, hf_repo = huggingface_settings()
    can_upload = bool(token and hf_repo)
    if can_upload:
        logger.info("Hugging Face upload enabled for repo %s", hf_repo)
    else:
        logger.warning(
            "HF_TOKEN or HF_REPO is missing. Skipping Hugging Face upload and "
            "keeping local checkpoints. The instance will not be destroyed."
        )

    previous_upload = None
    previous_run_dir: Path | None = None
    uploads_ok = can_upload
    training_ok = True
    analysis_ok = True
    train_script = repo_root / "scripts/train_text2brain.py"

    for index, experiment_name in enumerate(experiment_names, start=1):
        logger.info(
            "[%s/%s] Preparing %s (output_activation=%s, loss_name=%s)",
            index,
            len(experiment_names),
            experiment_name,
            registry[experiment_name].get("output_activation"),
            registry[experiment_name].get("loss_name"),
        )
        if previous_upload is not None and previous_run_dir is not None:
            logger.info("Waiting for upload of %s to finish", previous_run_dir)
            if wait_for_upload(previous_upload):
                logger.info("Upload succeeded for %s; deleting local checkpoints", previous_run_dir)
                delete_checkpoints(previous_run_dir)
            else:
                uploads_ok = False
                logger.error("Upload failed for %s; keeping checkpoints.", previous_run_dir)

        config = build_experiment_config(base_config, registry, experiment_name)
        config_path = repo_root / "outputs" / "experiment_configs" / f"{experiment_name}.json"
        write_experiment_config(config, config_path)
        run_dir = experiment_run_dir(
            repo_root, config.checkpoint_dir, config.experiment_name, config.seed
        )
        logger.info("Wrote config %s", config_path)
        logger.info("Launching training for %s; run dir %s", experiment_name, run_dir)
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
            logger.error(
                "Training failed for %s with exit code %s",
                experiment_name,
                completed.returncode,
            )
            training_ok = False
            uploads_ok = False
            break
        logger.info("Training finished for %s", experiment_name)
        analysis_code = run_experiment_analysis(
            repo_root, experiments_path, experiment_name
        )
        if analysis_code != 0:
            logger.error(
                "Analysis failed for %s with exit code %s",
                experiment_name,
                analysis_code,
            )
            analysis_ok = False
        else:
            logger.info("Analysis finished for %s", experiment_name)

        previous_run_dir = run_dir
        if can_upload:
            path_in_repo = f"{config.experiment_name}/seed{config.seed}"
            logger.info("Uploading %s to %s/%s", run_dir, hf_repo, path_in_repo)
            previous_upload = start_background_upload(
                run_dir, hf_repo, path_in_repo, cwd=repo_root
            )
            logger.info("Background upload started (pid %s)", previous_upload.pid)
        else:
            logger.info("Skipping upload for %s (Hugging Face not configured)", experiment_name)
            previous_upload = None

    if previous_upload is not None and previous_run_dir is not None:
        logger.info("Waiting for last upload of %s to finish", previous_run_dir)
        if wait_for_upload(previous_upload):
            logger.info("Last upload succeeded; deleting local checkpoints in %s", previous_run_dir)
            delete_checkpoints(previous_run_dir)
        else:
            uploads_ok = False
            logger.error("Upload failed for %s; keeping checkpoints.", previous_run_dir)

    logger.info(
        "All experiment steps done. training_ok=%s analysis_ok=%s uploads_ok=%s",
        training_ok,
        analysis_ok,
        uploads_ok,
    )
    destroy_this_instance(
        uploads_ok=uploads_ok,
        keep_alive=args.keep_alive,
        analysis_ok=analysis_ok,
    )
    if not training_ok:
        logger.error("Exiting with status 1 because training failed.")
        return 1
    if not analysis_ok:
        logger.error("Exiting with status 1 because analysis failed.")
        return 1
    if can_upload and not uploads_ok:
        logger.error("Exiting with status 1 because an upload failed.")
        return 1
    logger.info("Exiting with status 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
