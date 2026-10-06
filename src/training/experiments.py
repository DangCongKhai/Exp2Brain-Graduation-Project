"""Load experiment overlays, upload runs to Hugging Face, and tear down the pod."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from src.training.config import TrainConfig, load_train_config, merge_train_config

logger = logging.getLogger(__name__)

LAST_CHECKPOINT_NAME = "last.ckpt"


def load_experiment_registry(path: Path | str) -> dict[str, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Experiment registry must be a JSON object: {path}")
    return payload


def select_experiment_names(
    registry: dict[str, dict], only: str | None = None
) -> list[str]:
    if not only:
        return list(registry)
    names = [name.strip() for name in only.split(",") if name.strip()]
    missing = [name for name in names if name not in registry]
    if missing:
        raise ValueError(f"Unknown experiment names: {', '.join(missing)}")
    return names


def build_experiment_config(
    base_config: TrainConfig,
    registry: dict[str, dict],
    experiment_name: str,
) -> TrainConfig:
    overlay = registry.get(experiment_name)
    if overlay is None:
        raise ValueError(f"Unknown experiment name: {experiment_name}")
    return merge_train_config(base_config, overlay, experiment_name)


def collect_upload_paths(run_dir: Path) -> list[Path]:
    """best checkpoints, train_config.json, and logs. Skip last.ckpt."""
    selected: list[Path] = []
    train_config = run_dir / "train_config.json"
    if train_config.exists():
        selected.append(train_config)
    logs_dir = run_dir / "logs"
    if logs_dir.is_dir():
        selected.append(logs_dir)
    checkpoints_dir = run_dir / "checkpoints"
    if checkpoints_dir.is_dir():
        for path in sorted(checkpoints_dir.iterdir()):
            if path.name == LAST_CHECKPOINT_NAME:
                continue
            selected.append(path)
    return selected


def stage_run_for_upload(run_dir: Path, staging_dir: Path) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    selected = collect_upload_paths(run_dir)
    logger.info(
        "Copying %s item(s) from %s to %s: %s",
        len(selected),
        run_dir,
        staging_dir,
        ", ".join(path.name for path in selected) or "(nothing)",
    )
    for path in selected:
        destination = staging_dir / path.name
        if path.is_dir():
            shutil.copytree(path, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(path, destination)
    return staging_dir


def upload_run_dir(staging_dir: Path, hf_repo: str, path_in_repo: str) -> None:
    from huggingface_hub import HfApi

    logger.info("Uploading %s to %s:%s", staging_dir, hf_repo, path_in_repo)
    HfApi().upload_folder(
        folder_path=str(staging_dir),
        repo_id=hf_repo,
        path_in_repo=path_in_repo,
        ignore_patterns=["**/last.ckpt"],
    )
    logger.info("Finished upload to %s:%s", hf_repo, path_in_repo)


def huggingface_settings() -> tuple[str | None, str | None]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    repo = os.environ.get("HF_REPO")
    return token, repo


def delete_checkpoints(run_dir: Path) -> None:
    checkpoints_dir = run_dir / "checkpoints"
    if checkpoints_dir.is_dir():
        logger.info("Deleting %s", checkpoints_dir)
        shutil.rmtree(checkpoints_dir)
        return
    logger.info("No checkpoints directory to delete at %s", checkpoints_dir)


def destroy_this_instance(*, uploads_ok: bool, keep_alive: bool = False) -> None:
    if keep_alive:
        logger.info("Keeping the instance alive (--keep-alive).")
        return
    if not uploads_ok:
        logger.warning("Skipping destroy because uploads did not all succeed.")
        return
    pod_id = os.environ.get("RUNPOD_POD_ID")
    if pod_id:
        logger.info("Deleting RunPod instance %s", pod_id)
        completed = subprocess.run(
            ["runpodctl", "pod", "delete", pod_id], check=False
        )
        if completed.returncode != 0:
            logger.error("runpodctl failed to delete pod %s", pod_id)
        else:
            logger.info("runpodctl delete issued for %s", pod_id)
        return
    vast_id = os.environ.get("CONTAINER_ID")
    if vast_id:
        logger.info("Destroying Vast instance %s", vast_id)
        completed = subprocess.run(
            ["vastai", "destroy", "instance", vast_id], check=False
        )
        if completed.returncode != 0:
            logger.error("vastai failed to destroy instance %s", vast_id)
        else:
            logger.info("vastai destroy issued for %s", vast_id)
        return
    logger.info("Not running on RunPod or Vast; nothing to destroy.")


def start_background_upload(
    staging_dir: Path,
    hf_repo: str,
    path_in_repo: str,
    *,
    python_executable: str | None = None,
    cwd: Path | str | None = None,
) -> subprocess.Popen:
    executable = python_executable or sys.executable
    return subprocess.Popen(
        [
            executable,
            "-c",
            (
                "from src.training.experiments import upload_run_dir; "
                "from pathlib import Path; "
                f"upload_run_dir(Path({str(staging_dir)!r}), {hf_repo!r}, {path_in_repo!r})"
            ),
        ],
        cwd=str(cwd) if cwd is not None else None,
    )


def wait_for_upload(process: subprocess.Popen | None) -> bool:
    if process is None:
        logger.info("No upload process to wait for.")
        return False
    logger.info("Waiting for upload pid %s", process.pid)
    returncode = process.wait()
    logger.info("Upload pid %s exited with %s", process.pid, returncode)
    return returncode == 0


def write_experiment_config(config: TrainConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_base_and_registry(
    repo_root: Path,
    base_config_path: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[TrainConfig, dict[str, dict]]:
    base_path = base_config_path or (repo_root / "configs/train_text2brain.json")
    experiments_path = registry_path or (repo_root / "configs/experiments_text2brain.json")
    return load_train_config(base_path), load_experiment_registry(experiments_path)
