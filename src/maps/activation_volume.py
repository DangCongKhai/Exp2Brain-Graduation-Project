"""Convert peak coordinates into cropped 4 mm MNI activation maps."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.inventory import write_jsonl
from src.schemas import ActivationMapIndexRecord
from src.tables.llm_coord_space import normalize_coordinate_space

logger = logging.getLogger(__name__)

FULL_SHAPE = (46, 55, 46)
CROP_SHAPE = (40, 48, 40)
VOXEL_SIZE_MM = 4.0
ORIGIN_MM = (-90.0, -126.0, -72.0)
GAUSSIAN_FWHM_MM = 9.0
CROP_SLICES = (slice(3, -3), slice(3, -4), slice(None, -6))
BRAIN_MASK_FILENAME = "brain_mask.npy"
_FWHM_TO_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def millimetres_to_voxel(x: float, y: float, z: float) -> tuple[int, int, int]:
    voxel_i = int(round((x - ORIGIN_MM[0]) / VOXEL_SIZE_MM))
    voxel_j = int(round((y - ORIGIN_MM[1]) / VOXEL_SIZE_MM))
    voxel_k = int(round((z - ORIGIN_MM[2]) / VOXEL_SIZE_MM))
    return voxel_i, voxel_j, voxel_k


def voxel_to_millimetres(
    voxel_i: int, voxel_j: int, voxel_k: int
) -> tuple[float, float, float]:
    x = ORIGIN_MM[0] + VOXEL_SIZE_MM * voxel_i
    y = ORIGIN_MM[1] + VOXEL_SIZE_MM * voxel_j
    z = ORIGIN_MM[2] + VOXEL_SIZE_MM * voxel_k
    return x, y, z


def voxel_is_in_full_grid(voxel_i: int, voxel_j: int, voxel_k: int) -> bool:
    return (
        0 <= voxel_i < FULL_SHAPE[0]
        and 0 <= voxel_j < FULL_SHAPE[1]
        and 0 <= voxel_k < FULL_SHAPE[2]
    )


def coordinates_to_mni(
    coordinates: list[list[float]] | list[tuple[float, float, float]],
    coordinate_space: str,
) -> list[tuple[float, float, float]]:
    """Map reported peaks to MNI millimetres.

    Talairach peaks use Lancaster ``tal2icbm_other``. MNI and unknown stay as-is.

    Args:
        coordinates (list[list[float]] | list[tuple[float, float, float]]):
            Peak (x, y, z) triples in millimetres.
        coordinate_space (str): ``MNI``, ``Talairach``, or ``unknown``.

    Returns:
        list[tuple[float, float, float]]: Peaks in MNI millimetres.
    """
    peaks: list[tuple[float, float, float]] = []
    for coordinate in coordinates:
        if len(coordinate) != 3:
            continue
        peaks.append((float(coordinate[0]), float(coordinate[1]), float(coordinate[2])))
    if not peaks:
        return []
    space = normalize_coordinate_space(coordinate_space)
    if space != "Talairach":
        return peaks
    from nimare.utils import tal2mni

    converted = tal2mni(np.asarray(peaks, dtype=np.float64))
    return [(float(x), float(y), float(z)) for x, y, z in converted]


def gaussian_sigma_mm(fwhm_mm: float = GAUSSIAN_FWHM_MM) -> float:
    return float(fwhm_mm / _FWHM_TO_SIGMA)


def rasterize_mni_coordinates(
    coordinates: list[tuple[float, float, float]],
    *,
    fwhm_mm: float = GAUSSIAN_FWHM_MM,
) -> tuple[np.ndarray, int, int]:
    """Place FWHM Gaussians on the full 4 mm MNI grid.

    Args:
        coordinates (list[tuple[float, float, float]]): MNI peaks in millimetres.
        fwhm_mm (float): Gaussian full width at half maximum.

    Returns:
        tuple[np.ndarray, int, int]: Full ``(46, 55, 46)`` volume, in-grid count,
        and out-of-grid count.
    """
    volume = np.zeros(FULL_SHAPE, dtype=np.float32)
    n_peaks_in_grid = 0
    n_peaks_out_of_grid = 0
    if not coordinates:
        return volume, n_peaks_in_grid, n_peaks_out_of_grid

    axis_i = np.arange(FULL_SHAPE[0], dtype=np.float32)
    axis_j = np.arange(FULL_SHAPE[1], dtype=np.float32)
    axis_k = np.arange(FULL_SHAPE[2], dtype=np.float32)
    grid_i, grid_j, grid_k = np.meshgrid(axis_i, axis_j, axis_k, indexing="ij")
    xs = ORIGIN_MM[0] + VOXEL_SIZE_MM * grid_i
    ys = ORIGIN_MM[1] + VOXEL_SIZE_MM * grid_j
    zs = ORIGIN_MM[2] + VOXEL_SIZE_MM * grid_k
    sigma_mm = gaussian_sigma_mm(fwhm_mm)
    two_sigma_squared = 2.0 * sigma_mm * sigma_mm

    for x, y, z in coordinates:
        voxel_i, voxel_j, voxel_k = millimetres_to_voxel(x, y, z)
        if not voxel_is_in_full_grid(voxel_i, voxel_j, voxel_k):
            n_peaks_out_of_grid += 1
            continue
        n_peaks_in_grid += 1
        distance_squared = (xs - x) ** 2 + (ys - y) ** 2 + (zs - z) ** 2
        volume += np.exp(-distance_squared / two_sigma_squared).astype(np.float32)
    return volume, n_peaks_in_grid, n_peaks_out_of_grid


def full_mni_affine() -> np.ndarray:
    return np.array(
        [
            [VOXEL_SIZE_MM, 0.0, 0.0, ORIGIN_MM[0]],
            [0.0, VOXEL_SIZE_MM, 0.0, ORIGIN_MM[1]],
            [0.0, 0.0, VOXEL_SIZE_MM, ORIGIN_MM[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def cropped_mni_affine() -> np.ndarray:
    """Affine of the cropped 4 mm grid, mapping voxel index to MNI millimetres."""
    start_voxel = [
        0 if crop_slice.start is None else int(crop_slice.start)
        for crop_slice in CROP_SLICES
    ]
    origin = [
        ORIGIN_MM[axis] + VOXEL_SIZE_MM * start_voxel[axis] for axis in range(3)
    ]
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = VOXEL_SIZE_MM
    affine[1, 1] = VOXEL_SIZE_MM
    affine[2, 2] = VOXEL_SIZE_MM
    affine[0, 3] = origin[0]
    affine[1, 3] = origin[1]
    affine[2, 3] = origin[2]
    return affine


def load_full_brain_mask(resolution: int = 4) -> np.ndarray:
    """Resample the 4 mm MNI152 brain mask onto the project full grid."""
    from nilearn.datasets import load_mni152_brain_mask
    from nilearn.image import resample_img

    source = load_mni152_brain_mask(resolution=resolution)
    resampled = resample_img(
        source,
        target_affine=full_mni_affine(),
        target_shape=FULL_SHAPE,
        interpolation="nearest",
    )
    return (np.asanyarray(resampled.dataobj) > 0).astype(np.float32)


def apply_brain_mask(volume: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    if volume.shape != brain_mask.shape:
        raise ValueError(
            f"Volume shape {volume.shape} does not match mask shape {brain_mask.shape}"
        )
    return volume * brain_mask


def crop_activation_volume(volume: np.ndarray) -> np.ndarray:
    if volume.shape != FULL_SHAPE:
        raise ValueError(f"Expected full volume {FULL_SHAPE}, got {volume.shape}")
    cropped = np.ascontiguousarray(volume[CROP_SLICES], dtype=np.float32)
    if cropped.shape != CROP_SHAPE:
        raise ValueError(f"Crop produced {cropped.shape}, expected {CROP_SHAPE}")
    return cropped


def build_cropped_activation_volume(
    coordinates: list[list[float]] | list[tuple[float, float, float]],
    coordinate_space: str,
    *,
    fwhm_mm: float = GAUSSIAN_FWHM_MM,
    brain_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int] | None:
    """Rasterize peaks, optionally mask, and crop to the decoder target shape.

    Args:
        coordinates (list[list[float]] | list[tuple[float, float, float]]):
            Reported peaks.
        coordinate_space (str): ``MNI``, ``Talairach``, or ``unknown``.
        fwhm_mm (float): Gaussian full width at half maximum.
        brain_mask (np.ndarray | None): Full-grid mask. ``None`` leaves the
            rasterized volume unmasked.

    Returns:
        tuple[np.ndarray, int, int] | None: Cropped volume and peak counts, or
        ``None`` when no peak lands inside the full grid or the cropped volume
        is all zeros after masking.
    """
    mni_coordinates = coordinates_to_mni(coordinates, coordinate_space)
    full_volume, n_peaks_in_grid, n_peaks_out_of_grid = rasterize_mni_coordinates(
        mni_coordinates, fwhm_mm=fwhm_mm
    )
    if n_peaks_in_grid == 0:
        return None
    if brain_mask is not None:
        full_volume = apply_brain_mask(full_volume, brain_mask)
    cropped = crop_activation_volume(full_volume)
    if float(np.max(cropped)) <= 0:
        return None
    return cropped, n_peaks_in_grid, n_peaks_out_of_grid


def activation_map_relative_path(pmid: int, table_id: str, block_id: str) -> Path:
    return Path(str(int(pmid))) / f"{_safe_filename_part(table_id)}__{_safe_filename_part(block_id)}.npy"


def _safe_filename_part(value: str) -> str:
    return str(value).replace("/", "_").replace("\\", "_")


def write_activation_maps(
    records: list[dict[str, Any]],
    output_dir: Path | str,
    *,
    brain_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Write one cropped ``.npy`` per block and an index JSONL.

    Args:
        records (list[dict[str, Any]]): Experiment-block rows.
        output_dir (Path | str): Directory for maps and ``index.jsonl``.
        brain_mask (np.ndarray | None): Full-grid mask. ``None`` loads the
            resampled MNI152 mask.

    Returns:
        list[dict[str, Any]]: Index rows that were written.
    """
    maps_dir = Path(output_dir)
    maps_dir.mkdir(parents=True, exist_ok=True)
    if brain_mask is None:
        brain_mask = load_full_brain_mask()
    cropped_mask = crop_activation_volume(brain_mask)
    np.save(maps_dir / BRAIN_MASK_FILENAME, cropped_mask)
    index_rows: list[dict[str, Any]] = []
    n_skipped_empty = 0
    n_skipped_out_of_grid = 0
    n_skipped_nonpeak = 0

    for record in records:
        if (record.get("target_role") or "activation_peak") != "activation_peak":
            n_skipped_nonpeak += 1
            continue
        coordinates = record.get("coordinates") or []
        if not coordinates:
            n_skipped_empty += 1
            continue
        original_space = normalize_coordinate_space(record.get("coordinate_space"))
        built = build_cropped_activation_volume(
            coordinates, original_space, brain_mask=brain_mask
        )
        if built is None:
            n_skipped_out_of_grid += 1
            continue
        cropped, n_peaks_in_grid, n_peaks_out_of_grid = built
        pmid = int(record["pmid"])
        table_id = str(record["table_id"])
        block_id = str(record["block_id"])
        relative_path = activation_map_relative_path(pmid, table_id, block_id)
        npy_path = maps_dir / relative_path
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, cropped)
        index_rows.append(
            ActivationMapIndexRecord(
                pmid=pmid,
                pmcid=int(record.get("pmcid") or 0),
                table_id=table_id,
                block_id=block_id,
                split=str(record.get("split") or "train"),
                coordinate_space=original_space,
                assumed_mni=original_space == "unknown",
                n_coordinates=len(coordinates),
                n_peaks_in_grid=n_peaks_in_grid,
                n_peaks_out_of_grid=n_peaks_out_of_grid,
                output_shape=list(cropped.shape),
                npy_path=relative_path.as_posix(),
            ).model_dump()
        )

    write_jsonl(index_rows, maps_dir / "index.jsonl")
    logger.info(
        "Wrote %s activation maps (%s empty, %s out of grid, %s non-peak)",
        len(index_rows),
        n_skipped_empty,
        n_skipped_out_of_grid,
        n_skipped_nonpeak,
    )
    return index_rows
