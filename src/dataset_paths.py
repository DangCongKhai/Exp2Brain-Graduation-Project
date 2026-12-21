"""Locations of one versioned dataset under ``data/<name>/``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

DEFAULT_DATASET_NAME = "v4_short_query"
LEGACY_PROCESSED_PREFIX = "data/processed/"


class DatasetPaths(BaseModel):
    """Processed outputs and quarantine files for one dataset version."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    root: Path
    processed: Path
    quarantine: Path


def resolve_dataset_paths(repo_root: Path | str, dataset_name: str) -> DatasetPaths:
    """Build the folder layout for a dataset name.

    Args:
        repo_root (Path | str): Repository root.
        dataset_name (str): Folder name under ``data/``.

    Returns:
        DatasetPaths: Root, processed, and quarantine paths. They may not exist yet.
    """
    root = Path(repo_root) / "data" / dataset_name
    return DatasetPaths(
        name=dataset_name,
        root=root,
        processed=root / "processed",
        quarantine=root / "quarantine",
    )


def create_dataset_from_parent(
    repo_root: Path | str,
    dataset_name: str,
    parent_name: str,
) -> DatasetPaths:
    """Copy a parent dataset, leaving activation maps to be rebuilt.

    Args:
        repo_root (Path | str): Repository root.
        dataset_name (str): New dataset folder name.
        parent_name (str): Existing dataset to copy.

    Returns:
        DatasetPaths: The new dataset. ``activation_maps`` is not copied.

    Raises:
        FileExistsError: The destination dataset folder already exists.
        FileNotFoundError: The parent has no ``processed`` folder.
    """
    destination = resolve_dataset_paths(repo_root, dataset_name)
    if destination.root.exists():
        raise FileExistsError(f"Dataset already exists: {destination.root}")
    parent = resolve_dataset_paths(repo_root, parent_name)
    if not parent.processed.is_dir():
        raise FileNotFoundError(f"Parent dataset has no processed folder: {parent.processed}")
    shutil.copytree(
        parent.processed,
        destination.processed,
        ignore=shutil.ignore_patterns("activation_maps"),
    )
    if parent.quarantine.is_dir():
        shutil.copytree(parent.quarantine, destination.quarantine)
    else:
        destination.quarantine.mkdir(parents=True, exist_ok=True)
    return destination


def ensure_dataset_dirs(paths: DatasetPaths) -> DatasetPaths:
    """Create the processed and quarantine folders when they are missing.

    Args:
        paths (DatasetPaths): Dataset locations.

    Returns:
        DatasetPaths: The same paths, after the folders exist.
    """
    paths.processed.mkdir(parents=True, exist_ok=True)
    paths.quarantine.mkdir(parents=True, exist_ok=True)
    return paths


def dataset_paths_from_args(args: Any) -> DatasetPaths:
    """Resolve ``--dataset`` and copy ``--from-dataset`` once.

    Args:
        args: Namespace with ``repo_root``, ``dataset``, and ``from_dataset``.

    Returns:
        DatasetPaths: Folders for this run. A missing dataset is copied from
        the parent, or created empty.
    """
    repo_root = Path(args.repo_root)
    dataset_name = getattr(args, "dataset", None) or DEFAULT_DATASET_NAME
    destination = resolve_dataset_paths(repo_root, dataset_name)
    parent_name = getattr(args, "from_dataset", None)
    if parent_name and not destination.root.exists():
        return create_dataset_from_parent(repo_root, dataset_name, parent_name)
    return ensure_dataset_dirs(destination)


def git_commit(repo_root: Path | str) -> str:
    """Return the current commit, or an empty string outside a git checkout.

    Args:
        repo_root (Path | str): Repository root.

    Returns:
        str: ``git rev-parse HEAD``, or ``""`` when git cannot answer.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def write_dataset_manifest(
    paths: DatasetPaths,
    *,
    repo_root: Path | str,
    step: str,
    cli_args: dict[str, Any],
    parent_dataset: str | None = None,
    fingerprints: dict[str, str] | None = None,
) -> Path:
    """Record which command produced the latest files for one pipeline step.

    Args:
        paths (DatasetPaths): Dataset that was written.
        repo_root (Path | str): Repository root, used for the git commit.
        step (str): Pipeline step name.
        cli_args (dict[str, Any]): JSON-safe arguments for that step.
        parent_dataset (str | None): Dataset this one was copied from.
        fingerprints (dict[str, str] | None): Rewrite and paraphrase hashes.

    Returns:
        Path: ``processed/manifest.json``.
    """
    manifest_path = paths.processed / "manifest.json"
    payload: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    payload["dataset"] = paths.name
    if parent_dataset:
        payload["parent_dataset"] = parent_dataset
    payload["git_commit"] = git_commit(repo_root)
    steps = payload.get("steps")
    if not isinstance(steps, dict):
        steps = {}
    steps[step] = {
        "cli": cli_args,
        "fingerprints": fingerprints or {},
    }
    payload["steps"] = steps
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def resolve_processed_path(repo_root: Path | str, path_value: str | Path) -> Path:
    """Resolve a data path, following the v4 move off ``data/processed``.

    Args:
        repo_root (Path | str): Repository root.
        path_value (str | Path): Path stored in a config. Absolute paths are kept.

    Returns:
        Path: The path when it exists. A missing ``data/processed/...`` path is
        redirected to ``data/v4_short_query/processed/...`` when that file exists.
    """
    path = Path(path_value)
    if path.is_absolute():
        return path
    resolved = Path(repo_root) / path
    text = path.as_posix()
    if resolved.exists() or not text.startswith(LEGACY_PROCESSED_PREFIX):
        return resolved
    suffix = text[len(LEGACY_PROCESSED_PREFIX) :]
    migrated = (
        Path(repo_root) / "data" / DEFAULT_DATASET_NAME / "processed" / suffix
    )
    if migrated.exists():
        return migrated
    return resolved
