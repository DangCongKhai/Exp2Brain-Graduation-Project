"""Dataset folder layout and training-path fallback."""

from pathlib import Path

import pytest

from src.dataset_paths import (
    create_dataset_from_parent,
    resolve_dataset_paths,
    resolve_processed_path,
)
from src.training.config import TrainConfig, merge_train_config


def test_create_dataset_from_parent_skips_activation_maps(tmp_path: Path):
    parent = resolve_dataset_paths(tmp_path, "v4_short_query")
    (parent.processed / "activation_maps").mkdir(parents=True)
    (parent.processed / "activation_maps" / "brain_mask.npy").write_bytes(b"map")
    (parent.processed / "experiment_blocks.jsonl").write_text("{}\n", encoding="utf-8")
    parent.quarantine.mkdir()
    (parent.quarantine / "bad.json").write_text("{}", encoding="utf-8")

    created = create_dataset_from_parent(tmp_path, "v5_short_query_tags", "v4_short_query")

    assert (created.processed / "experiment_blocks.jsonl").is_file()
    assert (created.quarantine / "bad.json").is_file()
    assert not (created.processed / "activation_maps").exists()
    with pytest.raises(FileExistsError):
        create_dataset_from_parent(tmp_path, "v5_short_query_tags", "v4_short_query")


def test_missing_legacy_processed_path_follows_v4(tmp_path: Path):
    migrated = (
        tmp_path / "data" / "v4_short_query" / "processed" / "experiment_blocks.jsonl"
    )
    migrated.parent.mkdir(parents=True)
    migrated.write_text("{}\n", encoding="utf-8")
    resolved = resolve_processed_path(
        tmp_path, "data/processed/experiment_blocks.jsonl"
    )
    assert resolved == migrated


def test_text_variant_checks_reject_a_flipped_direction():
    with pytest.raises(ValueError, match="direction_flipped"):
        TrainConfig(text_variant_checks=["ok", "direction_flipped"])


def test_dataset_name_rewrites_default_processed_paths():
    config = TrainConfig(dataset="v5_short_query_tags")
    assert config.experiment_blocks_path == (
        "data/v5_short_query_tags/processed/experiment_blocks.jsonl"
    )


def test_overlay_dataset_replaces_paths_derived_from_the_base_dataset():
    base = TrainConfig(dataset="v4_short_query")
    merged = merge_train_config(base, {"dataset": "v5_short_query_tags"}, "v5_run")
    assert merged.experiment_blocks_path == (
        "data/v5_short_query_tags/processed/experiment_blocks.jsonl"
    )
    assert merged.activation_index_path == (
        "data/v5_short_query_tags/processed/activation_maps/index.jsonl"
    )
    assert merged.activation_maps_root == (
        "data/v5_short_query_tags/processed/activation_maps"
    )
    assert merged.brain_mask_path == (
        "data/v5_short_query_tags/processed/activation_maps/brain_mask.npy"
    )


def test_overlay_keeps_an_explicit_path_when_it_changes_dataset():
    base = TrainConfig(dataset="v4_short_query")
    merged = merge_train_config(
        base,
        {"dataset": "v5_short_query_tags", "brain_mask_path": "custom/mask.npy"},
        "v5_run",
    )
    assert merged.brain_mask_path == "custom/mask.npy"
    assert merged.experiment_blocks_path == (
        "data/v5_short_query_tags/processed/experiment_blocks.jsonl"
    )
