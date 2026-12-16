"""Unit tests for external HCP/IBC benchmark metrics and helpers."""

from pathlib import Path

import nibabel as nib
import numpy as np

from src.benchmark.metrics import dice_auc, dice_coefficient, top_k_binary_mask
from src.benchmark.predictors import MeanTrainingMapPredictor
from src.benchmark.reliability import select_above_mean
from src.benchmark.space import resample_to_cropped_mni
from src.maps.activation_volume import CROP_SHAPE, cropped_mni_affine


def _mask() -> np.ndarray:
    mask = np.zeros(CROP_SHAPE, dtype=bool)
    mask[5:15, 5:15, 5:15] = True
    return mask


def test_top_k_and_dice_auc_is_perfect_for_identical_maps():
    mask = _mask()
    volume = np.zeros(CROP_SHAPE, dtype=np.float32)
    volume[mask] = np.linspace(0.1, 1.0, int(mask.sum()), dtype=np.float32)
    selected = top_k_binary_mask(volume, mask, 0.10)
    assert selected.sum() == max(1, int(round(0.10 * mask.sum())))
    assert dice_coefficient(selected, selected) == 1.0
    assert np.isclose(dice_auc(volume, volume, mask), 0.25, atol=1e-6)


def test_top_k_uses_signed_values_not_absolute_value():
    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[:] = True
    volume = np.array(
        [[[-5.0, -4.0], [3.0, 1.0]], [[0.5, -1.0], [2.0, -3.0]]],
        dtype=np.float32,
    )
    selected = top_k_binary_mask(volume, mask, 0.25)
    assert selected.sum() == 2
    assert selected[0, 1, 0]
    assert selected[1, 1, 0]
    assert not selected[0, 0, 0]


def test_resample_shape_matches_cropped_grid():
    source = np.zeros((20, 24, 20), dtype=np.float32)
    source[8:12, 8:12, 8:12] = 1.0
    affine = cropped_mni_affine().copy()
    affine[0, 0] = 8.0
    affine[1, 1] = 8.0
    affine[2, 2] = 8.0
    image = nib.Nifti1Image(source, affine)
    resampled = resample_to_cropped_mni(image)
    assert resampled.shape == CROP_SHAPE
    assert resampled.dtype == np.float32


def test_reliability_subset_keeps_scores_above_the_mean():
    scores = {"low": 0.02, "mid": 0.05, "high": 0.12, "higher": 0.20}
    reliable = select_above_mean(scores)
    assert reliable == {"high", "higher"}
    assert select_above_mean({}) == set()


def test_zero_outside_brain_for_plot_clears_background():
    from src.training.utilities import zero_outside_brain_for_plot

    mask = _mask()
    volume = np.full(CROP_SHAPE, 8.0, dtype=np.float32)
    volume[mask] = 0.2
    masked = zero_outside_brain_for_plot(volume, mask)
    assert np.all(masked[~mask] == 0.0)
    assert np.allclose(masked[mask], 0.2)


def test_query_terms_expand_hyphenated_contrasts():
    from src.benchmark.neurosynth_baseline import query_terms

    terms = query_terms("2-back vs 0-back")
    assert "back" in terms
    assert "2" in terms
    assert "2back" in terms
    assert "0back" in terms
    assert query_terms("Move tongue") == ["move", "tongue", "move tongue"]


def test_ngohgia_baseline_name_and_alias():
    from src.benchmark.predictors import OfficialText2BrainPredictor
    from src.benchmark.run import canonical_model_name

    assert OfficialText2BrainPredictor.name == "ngohgia_text2brain"
    assert canonical_model_name("official_text2brain") == "ngohgia_text2brain"
    assert canonical_model_name("neurosynth") == "neurosynth"


def test_overlap_label_volume_marks_target_prediction_and_intersection():
    from src.benchmark.metrics import overlap_label_volume

    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[:] = True
    prediction = np.zeros((2, 2, 2), dtype=np.float32)
    target = np.zeros((2, 2, 2), dtype=np.float32)
    prediction[0, 0, 0] = 5
    prediction[0, 0, 1] = 4
    target[0, 0, 0] = 5
    target[0, 1, 0] = 4
    labels = overlap_label_volume(prediction, target, mask, 0.25)
    assert labels[0, 0, 0] == 3
    assert labels[0, 0, 1] == 2
    assert labels[0, 1, 0] == 1
    assert labels.sum() == 6


def test_mean_map_predictor_ignores_text(tmp_path: Path):
    first = np.ones(CROP_SHAPE, dtype=np.float32)
    second = np.full(CROP_SHAPE, 3.0, dtype=np.float32)
    mask = np.zeros(CROP_SHAPE, dtype=np.float32)
    np.save(tmp_path / "a.npy", first)
    np.save(tmp_path / "b.npy", second)
    np.save(tmp_path / "brain_mask.npy", mask)
    predictor = MeanTrainingMapPredictor(
        [tmp_path / "a.npy", tmp_path / "b.npy", tmp_path / "brain_mask.npy"]
    )
    maps = predictor.predict(["Move tongue", "2-back vs 0-back"])
    assert len(maps) == 2
    assert np.allclose(maps[0], maps[1])
    assert np.allclose(maps[0], 2.0)
