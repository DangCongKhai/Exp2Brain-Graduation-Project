"""Seeded experiment runs and the cross-seed benchmark summary."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from src.benchmark.run import baseline_map_path, baseline_prediction_cache_dir
from src.benchmark.space import save_cropped_nifti
from src.maps.activation_volume import CROP_SHAPE
from src.training.config import merge_train_config, TrainConfig
from src.training.datamodule import training_text_pool_summary, write_training_text_pool
from src.training.experiments import build_experiment_config, load_base_and_registry


def _load_script(filename: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_requested_seeds_get_their_own_config_and_analysis_command(tmp_path: Path):
    runner = _load_script("run_experiments.py")
    assert runner.parse_seeds(None) is None
    assert runner.parse_seeds("43,44,45,46") == [43, 44, 45, 46]

    repo_root = Path(__file__).resolve().parents[1]
    base, registry = load_base_and_registry(
        repo_root, None, repo_root / "configs/experiments_v5_text2brain.json"
    )
    config = build_experiment_config(base, registry, "v5_relaxed_short_query_tags")
    seeded = config.model_copy(update={"seed": 43})
    assert seeded.seed == 43
    assert seeded.experiment_blocks_path == (
        "data/v5_short_query_tags/processed/experiment_blocks.jsonl"
    )
    assert seeded.brain_mask_path == (
        "data/v5_short_query_tags/processed/activation_maps/brain_mask.npy"
    )

    named = runner.experiment_config_path(
        tmp_path, "v5_relaxed_short_query_tags", 43, seeds_requested=True
    )
    assert named.name == "v5_relaxed_short_query_tags_seed43.json"
    default = runner.experiment_config_path(
        tmp_path, "v5_relaxed_short_query_tags", 42, seeds_requested=False
    )
    assert default.name == "v5_relaxed_short_query_tags.json"
    command = runner.analysis_command(
        tmp_path, tmp_path / "experiments.json", "v5_relaxed_short_query_tags", 43
    )
    assert command[command.index("--seed") + 1] == "43"


def test_overlay_seed_change_does_not_keep_the_base_dataset_paths():
    base = TrainConfig(dataset="v4_short_query", seed=42)
    merged = merge_train_config(
        base, {"dataset": "v5_short_query_tags", "seed": 43}, "v5_relaxed_short_query_tags"
    )
    assert merged.seed == 43
    assert merged.brain_mask_path.endswith(
        "v5_short_query_tags/processed/activation_maps/brain_mask.npy"
    )


def test_training_text_pool_counts_tokenized_variants(tmp_path: Path):
    summary = training_text_pool_summary(
        train_rows=[
            {"variant_input_ids": [[1], [2], [3]]},
            {"variant_input_ids": [[4]]},
            {},
        ],
        val_rows=[{}],
        test_rows=[{}, {}],
    )
    assert summary["n_train_maps"] == 3
    assert summary["n_val_maps"] == 1
    assert summary["n_test_maps"] == 2
    assert summary["n_distinct_training_sentences"] == 5
    assert summary["n_maps_with_only_original"] == 2
    assert summary["mean_pool_size"] == 5 / 3

    class _Ready:
        text_pool_summary = summary

    path = write_training_text_pool(_Ready(), tmp_path)
    assert json.loads(path.read_text())["n_distinct_training_sentences"] == 5


def _summary(our_dice: float, baseline_dice: float = 0.10) -> dict:
    return {
        "models": {
            "exp2brain": {
                "mean_dice_auc_all": our_dice,
                "mean_dice_auc_reliable": our_dice,
                "mean_pearson_all": 0.30,
                "mean_pearson_reliable": 0.31,
                "pairwise_accuracy": 0.62,
                "mean_between_query_corr": 0.62,
            },
            "text2brain": {
                "mean_dice_auc_all": baseline_dice,
                "mean_dice_auc_reliable": baseline_dice,
                "mean_pearson_all": 0.27,
                "mean_pearson_reliable": 0.32,
                "pairwise_accuracy": 0.64,
                "mean_between_query_corr": 0.63,
            },
            "neuroquery": {
                "mean_dice_auc_all": 0.09,
                "mean_dice_auc_reliable": 0.09,
                "mean_pearson_all": 0.26,
                "mean_pearson_reliable": 0.26,
                "pairwise_accuracy": 0.69,
                "mean_between_query_corr": 0.26,
            },
        }
    }


def _scores(model: str, dice: list[float]) -> list[dict[str, str]]:
    return [
        {
            "contrast_id": f"c{index}",
            "model": model,
            "dice_auc": str(value),
            "pearson_r": str(value),
            "failed": "False",
        }
        for index, value in enumerate(dice)
    ]


def test_holm_adjustment_and_bootstrap_interval():
    aggregator = _load_script("aggregate_benchmark_seeds.py")
    assert aggregator.holm_adjust([0.01, 0.03, 0.04]) == [0.03, 0.06, 0.06]
    assert aggregator.holm_adjust([None, 0.02])[0] is None

    identity = np.eye(5)
    zeros = np.zeros((5, 5))
    assert aggregator.pairwise_accuracy_from_similarity(identity) == 1.0
    assert aggregator.pairwise_accuracy_from_similarity(zeros) == 0.0
    interval = aggregator.bootstrap_pairwise_difference(
        identity,
        zeros,
        n_resamples=200,
        rng=np.random.default_rng(0),
    )
    assert interval["ci_low"] <= interval["mean"] <= interval["ci_high"]
    assert interval["mean"] > 0.5

    summaries = [_summary(0.12), _summary(0.11), _summary(0.09)]
    score_rows = []
    for summary in summaries:
        our_dice = summary["models"]["exp2brain"]["mean_dice_auc_all"]
        rows = _scores("exp2brain", [our_dice + index * 0.01 for index in range(5)])
        rows.extend(_scores("text2brain", [0.10 + index * 0.005 for index in range(5)]))
        rows.extend(_scores("neuroquery", [0.08 + index * 0.004 for index in range(5)]))
        score_rows.append(rows)
    report = aggregator.aggregate_seed_results(
        summaries,
        score_rows,
        {"exp2brain": identity, "text2brain": zeros, "neuroquery": zeros},
        n_bootstrap=50,
        rng=np.random.default_rng(1),
    )
    assert report["seed_wins"]["text2brain"]["mean_dice_auc_all"]["wins"] == 2
    assert report["criteria"]["dice_beats_text2brain"]["met"] is False
    assert report["criteria"]["between_query_correlation_below_0_70"]["met"] is True
    holm_p = report["paired_tests"]["dice_auc"]["text2brain"]["wilcoxon_p_holm"]
    assert holm_p is not None
    assert 0.0 <= holm_p <= 1.0


def _contrast_volume(hot_slice: slice) -> np.ndarray:
    volume = np.zeros(CROP_SHAPE, dtype=np.float32)
    volume[hot_slice, 8:16, 8:16] = 1.0
    return volume


def test_cached_baseline_maps_produce_pairwise_interval_without_seed_copies(
    tmp_path: Path,
):
    aggregator = _load_script("aggregate_benchmark_seeds.py")
    registry = [
        {
            "contrast_id": "LEFT",
            "query_text": "Move left hand",
            "hcp_path": "hcp/left.nii.gz",
        },
        {
            "contrast_id": "RIGHT",
            "query_text": "Move right hand",
            "hcp_path": "hcp/right.nii.gz",
        },
    ]
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

    left_target = _contrast_volume(slice(4, 12))
    right_target = _contrast_volume(slice(20, 28))
    save_cropped_nifti(left_target, tmp_path / "hcp/left.nii.gz")
    save_cropped_nifti(right_target, tmp_path / "hcp/right.nii.gz")

    brain_mask = np.zeros(CROP_SHAPE, dtype=bool)
    brain_mask[4:28, 8:16, 8:16] = True
    mask_path = tmp_path / "brain_mask.npy"
    np.save(mask_path, brain_mask)

    seed_dir = tmp_path / "outputs/external_benchmark/demo/seed42"
    save_cropped_nifti(left_target, seed_dir / "predictions/exp2brain/LEFT.nii.gz")
    save_cropped_nifti(right_target, seed_dir / "predictions/exp2brain/RIGHT.nii.gz")

    cache_dir = baseline_prediction_cache_dir(tmp_path)
    swapped_left = right_target
    swapped_right = left_target
    for model_name in ("text2brain", "neuroquery"):
        save_cropped_nifti(
            swapped_left,
            baseline_map_path(cache_dir, model_name, "LEFT", "Move left hand"),
        )
        save_cropped_nifti(
            swapped_right,
            baseline_map_path(cache_dir, model_name, "RIGHT", "Move right hand"),
        )

    similarity = aggregator._load_similarity_matrices(
        [seed_dir],
        tmp_path,
        mask_path,
        registry_path,
    )
    assert "exp2brain" in similarity
    assert "text2brain" in similarity
    assert "neuroquery" in similarity

    report = aggregator.aggregate_seed_results(
        [_summary(0.12)],
        [
            _scores("exp2brain", [0.12, 0.13])
            + _scores("text2brain", [0.10, 0.11])
            + _scores("neuroquery", [0.09, 0.10])
        ],
        similarity,
        n_bootstrap=40,
        rng=np.random.default_rng(0),
    )
    interval = report["pairwise_bootstrap"]["text2brain"]
    assert interval["ci_low"] <= interval["mean"] <= interval["ci_high"]
    assert report["criteria"]["pairwise_closed_gap_with_text2brain"]["reading"] != (
        "not_computed"
    )
