#!/usr/bin/env python3
"""Train a subset of Text2Brain experiments, upload to Hugging Face, then self-terminate.

Requires HF_TOKEN and HF_REPO on the pod. Use --only to split the grid across machines.
Use --keep-alive to skip RunPod/Vast destroy (local debug).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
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
        "--seeds",
        type=str,
        default=None,
        help=(
            "Comma-separated training seeds. Default: the seed stored in each "
            "experiment config."
        ),
    )
    parser.add_argument(
        "--keep-alive",
        action="store_true",
        help="Do not destroy the RunPod or Vast instance after the run.",
    )
    return parser


def parse_seeds(seeds_text: str | None) -> list[int] | None:
    """Parse ``--seeds`` into integers.

    Args:
        seeds_text (str | None): Comma-separated seeds, or ``None`` when the
            flag was omitted.

    Returns:
        list[int] | None: Seeds to train, or ``None`` to keep each config's seed.
    """
    if not seeds_text:
        return None
    seeds = [int(part.strip()) for part in seeds_text.split(",") if part.strip()]
    if not seeds:
        raise ValueError("--seeds needs at least one integer.")
    return seeds


def experiment_config_path(
    repo_root: Path,
    experiment_name: str,
    seed: int,
    *,
    seeds_requested: bool,
) -> Path:
    """Path of the written TrainConfig for one experiment and seed.

    Args:
        repo_root (Path): Repository root.
        experiment_name (str): Overlay name.
        seed (int): Training seed.
        seeds_requested (bool): True when ``--seeds`` was passed. Each seed then
            gets its own file so later seeds do not overwrite earlier ones.

    Returns:
        Path: ``outputs/experiment_configs/<name>_seed<seed>.json``, or
        ``<name>.json`` when the config's own seed is used.
    """
    filename = (
        f"{experiment_name}_seed{seed}.json"
        if seeds_requested
        else f"{experiment_name}.json"
    )
    return repo_root / "outputs" / "experiment_configs" / filename


def analysis_command(
    repo_root: Path,
    experiments_path: Path,
    experiment_name: str,
    seed: int,
) -> list[str]:
    """Build the analysis command for the seed that just finished training.

    Args:
        repo_root (Path): Repository root.
        experiments_path (Path): Registry that contains ``experiment_name``.
        experiment_name (str): Experiment that just finished training.
        seed (int): Seed of the run directory to score.

    Returns:
        list[str]: Command for ``analyze_experiments.py``.
    """
    return [
        sys.executable,
        str(repo_root / "scripts/analyze_experiments.py"),
        "--repo-root",
        str(repo_root),
        "--experiments",
        str(experiments_path),
        "--only",
        experiment_name,
        "--seed",
        str(seed),
        "--splits",
        "train,val,test",
        "--checkpoints",
        "best-corr,last",
    ]


def run_experiment_analysis(
    repo_root: Path,
    experiments_path: Path,
    experiment_name: str,
    seed: int,
) -> int:
    """Score best-corr and the final epoch checkpoint for one finished run.

    Args:
        repo_root (Path): Repository root.
        experiments_path (Path): Registry that contains ``experiment_name``.
        experiment_name (str): Experiment that just finished training.
        seed (int): Seed of the run directory to score.

    Returns:
        int: Process exit code from ``analyze_experiments.py``.
    """
    completed = subprocess.run(
        analysis_command(repo_root, experiments_path, experiment_name, seed),
        check=False,
    )
    return completed.returncode


def format_training_duration(elapsed_seconds: float) -> str:
    """Format a training duration as hours, minutes, and seconds.

    Args:
        elapsed_seconds (float): Wall time in seconds.

    Returns:
        str: Duration such as ``1h 2m 3s``.
    """
    total_seconds = max(int(elapsed_seconds), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes}m {seconds}s"


def write_train_time(
    run_dir: Path,
    experiment_name: str,
    exit_code: int,
    elapsed_seconds: float,
) -> Path:
    """Write the training-process wall time next to the run config.

    Args:
        run_dir (Path): Experiment run directory.
        experiment_name (str): Experiment that was trained.
        exit_code (int): Exit code of the training process.
        elapsed_seconds (float): Wall time of the training process.

    Returns:
        Path: Written ``train_time.json``.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "train_time.json"
    payload = {
        "experiment_name": experiment_name,
        "exit_code": exit_code,
        "elapsed_seconds": elapsed_seconds,
        "elapsed": format_training_duration(elapsed_seconds),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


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
    requested_seeds = parse_seeds(args.seeds)
    logger.info(
        "Will run %s experiment(s): %s%s",
        len(experiment_names),
        ", ".join(experiment_names) or "(none)",
        "" if requested_seeds is None else f" on seeds {requested_seeds}",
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

    jobs = [
        (experiment_name, seed)
        for experiment_name in experiment_names
        for seed in (requested_seeds if requested_seeds is not None else [None])
    ]
    for index, (experiment_name, seed) in enumerate(jobs, start=1):
        logger.info(
            "[%s/%s] Preparing %s seed %s (output_activation=%s, loss_name=%s)",
            index,
            len(jobs),
            experiment_name,
            seed if seed is not None else "config",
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
        if seed is not None:
            config = config.model_copy(update={"seed": seed})
        config_path = experiment_config_path(
            repo_root,
            experiment_name,
            config.seed,
            seeds_requested=requested_seeds is not None,
        )
        write_experiment_config(config, config_path)
        run_dir = experiment_run_dir(
            repo_root, config.checkpoint_dir, config.experiment_name, config.seed
        )
        logger.info("Wrote config %s", config_path)
        logger.info("Launching training for %s; run dir %s", experiment_name, run_dir)
        started = time.perf_counter()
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
        elapsed_seconds = time.perf_counter() - started
        duration = format_training_duration(elapsed_seconds)
        train_time_path = write_train_time(
            run_dir, experiment_name, completed.returncode, elapsed_seconds
        )
        logger.info(
            "Training process for %s took %s (exit %s). Wrote %s",
            experiment_name,
            duration,
            completed.returncode,
            train_time_path,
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
            repo_root, experiments_path, experiment_name, config.seed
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
