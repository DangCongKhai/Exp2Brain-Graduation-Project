"""Load the contrast registry and resample HCP and IBC maps."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from src.benchmark.schemas import ContrastRegistryEntry
from src.benchmark.space import resample_to_cropped_mni, save_cropped_nifti


def resolve_repo_path(repo_root: Path | str, relative_path: str) -> Path:
    """Resolve a path that may already be absolute."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return Path(repo_root) / path


def load_contrast_registry(registry_path: Path | str) -> list[ContrastRegistryEntry]:
    """Read the curated HCP/IBC contrast registry.

    Args:
        registry_path (Path | str): JSON list of contrast entries.

    Returns:
        list[ContrastRegistryEntry]: Registry rows in file order.
    """
    payload = json.loads(Path(registry_path).read_text())
    return [ContrastRegistryEntry.model_validate(row) for row in payload]


def load_hcp_maps(
    entries: list[ContrastRegistryEntry],
    repo_root: Path | str,
    reference_image: nib.Nifti1Image | None = None,
) -> dict[str, np.ndarray]:
    """Resample every HCP target onto the cropped grid.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        repo_root (Path | str): Repository root for relative HCP paths.
        reference_image: Optional resample target.

    Returns:
        dict[str, np.ndarray]: Cropped HCP volume by contrast id.
    """
    maps: dict[str, np.ndarray] = {}
    for entry in entries:
        image_path = resolve_repo_path(repo_root, entry.hcp_path)
        maps[entry.contrast_id] = resample_to_cropped_mni(image_path, reference_image)
    return maps


def ibc_paths_for_entry(
    entry: ContrastRegistryEntry,
    ibc_index: list[dict],
    repo_root: Path | str,
) -> list[Path]:
    """Collect subject/session IBC files for one registry contrast.

    Args:
        entry (ContrastRegistryEntry): Contrast that may name an IBC task.
        ibc_index (list[dict]): Records from ``data/external/ibc/index.json``.
        repo_root (Path | str): Repository root.

    Returns:
        list[Path]: Matching NIfTI paths. Empty when the contrast has no IBC key.
    """
    if entry.ibc_task is None or entry.ibc_contrast_definition is None:
        return []
    paths: list[Path] = []
    for record in ibc_index:
        if record.get("task") != entry.ibc_task:
            continue
        if record.get("contrast_definition") != entry.ibc_contrast_definition:
            continue
        paths.append(resolve_repo_path(repo_root, record["path"]))
    return paths


def average_ibc_group_map(
    entry: ContrastRegistryEntry,
    ibc_index: list[dict],
    repo_root: Path | str,
    cache_dir: Path | str,
    reference_image: nib.Nifti1Image | None = None,
) -> np.ndarray | None:
    """Average IBC subject maps for one contrast, using a NIfTI cache.

    Args:
        entry (ContrastRegistryEntry): Contrast to aggregate.
        ibc_index (list[dict]): IBC index records.
        repo_root (Path | str): Repository root.
        cache_dir (Path | str): Directory of cached group maps.
        reference_image: Optional resample target.

    Returns:
        np.ndarray | None: Cropped group map, or ``None`` when IBC has no match.
    """
    cache_path = Path(cache_dir) / f"{entry.contrast_id}.nii.gz"
    if cache_path.is_file():
        cached = np.asarray(nib.load(cache_path).dataobj, dtype=np.float32)
        return cached
    paths = ibc_paths_for_entry(entry, ibc_index, repo_root)
    if not paths:
        return None
    volumes = [resample_to_cropped_mni(path, reference_image) for path in paths]
    group_map = np.mean(np.stack(volumes, axis=0), axis=0).astype(np.float32)
    save_cropped_nifti(group_map, cache_path)
    return group_map


def load_ibc_group_maps(
    entries: list[ContrastRegistryEntry],
    repo_root: Path | str,
    cache_dir: Path | str,
    reference_image: nib.Nifti1Image | None = None,
) -> dict[str, np.ndarray]:
    """Build or load an IBC group map for every registry contrast that has one.

    Args:
        entries (list[ContrastRegistryEntry]): Registry rows.
        repo_root (Path | str): Repository root.
        cache_dir (Path | str): Cache directory for group NIfTIs.
        reference_image: Optional resample target.

    Returns:
        dict[str, np.ndarray]: Cropped IBC group map by contrast id.
    """
    index_path = Path(repo_root) / "data" / "external" / "ibc" / "index.json"
    ibc_index = json.loads(index_path.read_text())
    group_maps: dict[str, np.ndarray] = {}
    for entry in entries:
        group_map = average_ibc_group_map(
            entry,
            ibc_index,
            repo_root,
            cache_dir,
            reference_image,
        )
        if group_map is not None:
            group_maps[entry.contrast_id] = group_map
    return group_maps
