"""Resample external maps onto the project's cropped 4 mm MNI grid."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from nilearn.image import resample_to_img

from src.maps.activation_volume import CROP_SHAPE, cropped_mni_affine


def load_brain_mask(brain_mask_path: Path | str) -> np.ndarray:
    """Load the cropped brain mask used by training.

    Args:
        brain_mask_path (Path | str): ``.npy`` mask path.

    Returns:
        np.ndarray: Boolean mask of shape ``(40, 48, 40)``.
    """
    mask = np.load(brain_mask_path)
    if tuple(mask.shape) != CROP_SHAPE:
        raise ValueError(f"Brain mask shape {mask.shape} does not match {CROP_SHAPE}")
    return np.asarray(mask) > 0


def cropped_reference_image() -> nib.Nifti1Image:
    """Empty NIfTI that defines the cropped 4 mm evaluation grid."""
    return nib.Nifti1Image(np.zeros(CROP_SHAPE, dtype=np.float32), cropped_mni_affine())


def array_to_cropped_nifti(volume: np.ndarray) -> nib.Nifti1Image:
    """Wrap a cropped volume with the project affine.

    Args:
        volume (np.ndarray): Map of shape ``(40, 48, 40)``.

    Returns:
        nib.Nifti1Image: Image on the cropped MNI grid.
    """
    data = np.asarray(volume, dtype=np.float32)
    if tuple(data.shape) != CROP_SHAPE:
        raise ValueError(f"Expected volume shape {CROP_SHAPE}, got {data.shape}")
    return nib.Nifti1Image(data, cropped_mni_affine())


def resample_to_cropped_mni(
    source_image: nib.Nifti1Image | str | Path,
    reference_image: nib.Nifti1Image | None = None,
) -> np.ndarray:
    """Resample a NIfTI volume onto the cropped 4 mm grid.

    Args:
        source_image: Path or in-memory NIfTI already aligned to MNI.
        reference_image: Optional target image. Defaults to the cropped grid.

    Returns:
        np.ndarray: Float volume of shape ``(40, 48, 40)``.
    """
    reference = cropped_reference_image() if reference_image is None else reference_image
    resampled = resample_to_img(
        source_image,
        reference,
        interpolation="continuous",
        force_resample=True,
        copy_header=True,
    )
    data = np.asarray(resampled.dataobj, dtype=np.float32)
    if tuple(data.shape) != CROP_SHAPE:
        raise ValueError(f"Resampled shape {data.shape} does not match {CROP_SHAPE}")
    return data


def save_cropped_nifti(volume: np.ndarray, output_path: Path | str) -> Path:
    """Write a cropped volume as a NIfTI file.

    Args:
        volume (np.ndarray): Map of shape ``(40, 48, 40)``.
        output_path (Path | str): Destination ``.nii.gz`` path.

    Returns:
        Path: The written file.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(array_to_cropped_nifti(volume), destination)
    return destination
