"""Unit tests for external HCP/IBC benchmark metrics and helpers."""

import json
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


def test_exp2brain_and_text2brain_names():
    from src.benchmark.predictors import OfficialText2BrainPredictor, OurModelPredictor
    from src.benchmark.run import canonical_model_name, experiment_name

    assert OurModelPredictor.name == "exp2brain"
    assert OfficialText2BrainPredictor.name == "text2brain"
    assert canonical_model_name("official_text2brain") == "text2brain"
    assert canonical_model_name("ngohgia_text2brain") == "text2brain"
    assert canonical_model_name("full_none_peak_weighted_mse_corr_paraphrase_v1") == "exp2brain"
    assert canonical_model_name("neuroquery") == "neuroquery"
    assert experiment_name("outputs/text2brain/full_none_peak_weighted_mse_corr_paraphrase_v1/seed42") == (
        "full_none_peak_weighted_mse_corr_paraphrase_v1"
    )


def test_select_qualitative_contrasts_samples_winners_then_fills():
    import random

    from src.benchmark.run import select_qualitative_contrasts
    from src.benchmark.schemas import PerContrastScore

    def score(contrast_id: str, model: str, dice_auc: float) -> PerContrastScore:
        return PerContrastScore(
            contrast_id=contrast_id,
            query_text=contrast_id,
            model=model,
            dice_auc=dice_auc,
        )

    contrast_dice = {
        "win_high": {"exp2brain": 0.90, "text2brain": 0.40, "neuroquery": 0.30, "neurosynth": 0.10, "mean_train_map": 0.20},
        "win_mid": {"exp2brain": 0.40, "text2brain": 0.20, "neuroquery": 0.10, "neurosynth": 0.10, "mean_train_map": 0.10},
        "lose_high_ours": {"exp2brain": 0.35, "text2brain": 0.50, "neuroquery": 0.10, "neurosynth": 0.10, "mean_train_map": 0.10},
        "win_other": {"exp2brain": 0.30, "text2brain": 0.10, "neuroquery": 0.10, "neurosynth": 0.10, "mean_train_map": 0.10},
        "win_low": {"exp2brain": 0.20, "text2brain": 0.10, "neuroquery": 0.05, "neurosynth": 0.05, "mean_train_map": 0.05},
    }
    scores = [
        score(contrast_id, model, dice_auc)
        for contrast_id, model_scores in contrast_dice.items()
        for model, dice_auc in model_scores.items()
    ]
    winner_rows = [
        (0.90, "win_high"),
        (0.40, "win_mid"),
        (0.30, "win_other"),
        (0.20, "win_low"),
    ]
    winner_rows.sort(key=lambda item: (-item[0], item[1]))
    expected_sample = [
        contrast_id for _, contrast_id in random.Random(0).sample(winner_rows, 3)
    ]
    assert select_qualitative_contrasts(scores, limit=3) == expected_sample
    assert select_qualitative_contrasts(scores, limit=3) == expected_sample
    assert expected_sample != ["win_high", "win_mid", "win_other"]
    fewer_winners = [
        item
        for item in scores
        if item.contrast_id not in {"win_low", "win_other"}
    ]
    assert select_qualitative_contrasts(fewer_winners, limit=3) == [
        "win_high",
        "win_mid",
        "lose_high_ours",
    ]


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


def test_training_style_query_splits_the_first_contrast_word():
    from src.benchmark.query_style import to_training_style_query

    assert to_training_style_query("Listening to story vs mental additions") == (
        "Activation was greater for Listening to story than for mental additions."
    )
    assert to_training_style_query(
        "Move left foot vs right foot, hands and tongue"
    ) == (
        "Activation was greater for Move left foot than for right foot, hands and tongue."
    )
    assert to_training_style_query("positive versus Negative gambling outcome") == (
        "Activation was greater for positive than for Negative gambling outcome."
    )
    assert to_training_style_query("faces minus shapes") == (
        "Activation was greater for faces than for shapes."
    )
    assert to_training_style_query("Move left foot") == "Activation during Move left foot."
    assert to_training_style_query("Body image") == "Activation during Body image."
    assert "fixation" not in to_training_style_query("Body image")


def test_training_style_registry_changes_only_the_query():
    from src.benchmark.query_style import to_training_style_query

    repo_root = Path(__file__).resolve().parents[2]
    registry_dir = repo_root / "data" / "external" / "benchmark"
    original = json.loads(
        (registry_dir / "hcp_ibc_contrast_registry.json").read_text()
    )
    rewritten = json.loads(
        (registry_dir / "hcp_ibc_contrast_registry_training_style.json").read_text()
    )
    assert [row["contrast_id"] for row in rewritten] == [
        row["contrast_id"] for row in original
    ]
    assert len(rewritten) == 47
    for original_row, rewritten_row in zip(original, rewritten):
        assert rewritten_row["query_text"] == to_training_style_query(
            original_row["query_text"]
        )
        for field_name in (
            "hcp_path",
            "ibc_task",
            "ibc_contrast_definition",
            "paper_in_fig4",
        ):
            assert rewritten_row[field_name] == original_row[field_name]
        original_words = set(original_row["query_text"].lower().split())
        if "fixation" not in original_words:
            assert "fixation" not in rewritten_row["query_text"].lower()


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


class _CountingMapPredictor:
    name = "neuroquery"

    def __init__(self) -> None:
        self.predicted_queries: list[list[str]] = []

    def predict(self, queries: list[str]) -> list[np.ndarray]:
        self.predicted_queries.append(list(queries))
        fill_value = float(len(self.predicted_queries))
        return [
            np.full(CROP_SHAPE, fill_value, dtype=np.float32) for _ in queries
        ]


class _MissingTermPredictor:
    name = "neurosynth"

    def __init__(self) -> None:
        self.call_count = 0

    def predict_one(self, query: str) -> np.ndarray:
        self.call_count += 1
        raise KeyError(query)


def test_baseline_cache_skips_prediction_for_the_same_query(tmp_path: Path):
    from src.benchmark.run import predict_cached_baseline

    predictor = _CountingMapPredictor()
    query_rows = [("FACE", "Face image")]
    first_volumes, first_failures = predict_cached_baseline(
        predictor, query_rows, tmp_path
    )
    second_volumes, second_failures = predict_cached_baseline(
        predictor, query_rows, tmp_path
    )
    assert predictor.predicted_queries == [["Face image"]]
    assert first_failures == [""]
    assert second_failures == [""]
    assert np.allclose(first_volumes[0], second_volumes[0])

    changed_rows = [("FACE", "Face picture")]
    changed_volumes, _changed_failures = predict_cached_baseline(
        predictor, changed_rows, tmp_path
    )
    assert predictor.predicted_queries == [["Face image"], ["Face picture"]]
    assert not np.allclose(first_volumes[0], changed_volumes[0])

    restored_volumes, _restored_failures = predict_cached_baseline(
        predictor, query_rows, tmp_path
    )
    assert predictor.predicted_queries == [["Face image"], ["Face picture"]]
    assert np.allclose(first_volumes[0], restored_volumes[0])


def test_baseline_cache_keeps_a_vocabulary_miss(tmp_path: Path):
    from src.benchmark.run import predict_cached_baseline

    predictor = _MissingTermPredictor()
    query_rows = [("TONGUE", "Move tongue")]
    volumes, failures = predict_cached_baseline(predictor, query_rows, tmp_path)
    cached_volumes, cached_failures = predict_cached_baseline(
        predictor, query_rows, tmp_path
    )
    assert predictor.call_count == 1
    assert volumes == [None]
    assert cached_volumes == [None]
    assert failures == cached_failures
    assert failures[0]


def test_baseline_cache_version_change_predicts_again(tmp_path: Path):
    from src.benchmark import run as benchmark_run

    predictor = _CountingMapPredictor()
    query_rows = [("FACE", "Face image")]
    benchmark_run.predict_cached_baseline(predictor, query_rows, tmp_path)
    manifest_path = tmp_path / "neuroquery" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cache_version"] = 0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    benchmark_run.predict_cached_baseline(predictor, query_rows, tmp_path)
    assert predictor.predicted_queries == [["Face image"], ["Face image"]]
