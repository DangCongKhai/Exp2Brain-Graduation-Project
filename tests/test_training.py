"""Training config, map joining, batch collate, and MSE wiring."""

from pathlib import Path

import numpy as np
import torch

from src.training.config import (
    TrainConfig,
    experiment_run_dir,
    load_train_config,
    merge_train_config,
    resolve_resume_checkpoint,
)
from src.training.datamodule import (
    ActivationMapDataset,
    collate_token_volume,
    join_blocks_to_maps,
    select_train_subset,
    train_subset_manifest_records,
)
from src.training.lightning_module import (
    build_loss,
    learning_rate_schedule,
    load_cropped_brain_mask,
)
from src.training.metrics import mean_pearson_correlation, pearson_correlations


def test_load_train_config_defaults_and_json(tmp_path):
    config = TrainConfig()
    assert config.seed == 42
    assert config.batch_size == 16
    assert config.epochs == 1000
    assert config.early_stopping_patience == 200
    assert config.disable_early_stopping is False
    assert config.lr_schedule == "linear_warmup"
    assert config.train_subset_size is None
    assert config.loss_name == "mse"
    assert config.peak_weight == 10.0
    assert config.output_activation == "none"
    assert config.experiment_name == "default"
    assert config.brain_mask_path == "data/processed/activation_maps/brain_mask.npy"
    assert config.decoder_input_shape == [4, 5, 4]
    shipped = load_train_config(
        Path(__file__).resolve().parents[1] / "configs/train_text2brain.json"
    )
    assert shipped.pretrained_bert_dir == "allenai/scibert_scivocab_uncased"
    assert shipped.epochs == 1000
    assert shipped.early_stopping_patience == 200
    assert shipped.disable_early_stopping is False
    assert shipped.lr_schedule == "linear_warmup"
    assert shipped.train_subset_size is None
    assert shipped.loss_name == "mse"
    assert shipped.peak_weight == 10.0
    assert shipped.output_activation == "none"
    assert shipped.experiment_name == "default"
    assert shipped.brain_mask_path == "data/processed/activation_maps/brain_mask.npy"

    path = tmp_path / "train.json"
    path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    loaded = load_train_config(path)
    assert loaded.encoder_learning_rate == 1e-5
    assert loaded.decoder_learning_rate == 3e-2


def test_resolve_resume_checkpoint_prefers_explicit_then_last(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    earlier = checkpoint_dir / "last-epoch=003.ckpt"
    latest = checkpoint_dir / "last-epoch=010.ckpt"
    earlier.write_bytes(b"")
    latest.write_bytes(b"")
    assert resolve_resume_checkpoint(checkpoint_dir) == latest

    explicit = tmp_path / "best.ckpt"
    explicit.write_bytes(b"")
    assert (
        resolve_resume_checkpoint(checkpoint_dir, explicit) == explicit
    )
    relative = Path("outputs/custom.ckpt")
    assert (
        resolve_resume_checkpoint(
            checkpoint_dir, relative, repo_root=tmp_path
        )
        == tmp_path / relative
    )
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert resolve_resume_checkpoint(empty_dir) is None
    assert resolve_resume_checkpoint(checkpoint_dir, no_resume=True) is None
    assert (
        resolve_resume_checkpoint(checkpoint_dir, explicit, no_resume=True) == explicit
    )


def test_merge_train_config_sets_experiment_name_and_run_dir(tmp_path):
    merged = merge_train_config(
        TrainConfig(),
        {"output_activation": "sigmoid", "loss_name": "brain_masked_mse"},
        "sigmoid_brain_masked_mse",
    )
    assert merged.experiment_name == "sigmoid_brain_masked_mse"
    assert merged.output_activation == "sigmoid"
    assert merged.loss_name == "brain_masked_mse"
    run_dir = experiment_run_dir(tmp_path, merged.checkpoint_dir, merged.experiment_name, 42)
    assert run_dir == tmp_path / "outputs/text2brain/sigmoid_brain_masked_mse/seed42"


def test_select_train_subset_is_stable_for_one_seed():
    rows = [
        {"pmid": index, "table_id": "t", "block_id": f"b{index}", "n_peaks_in_grid": index}
        for index in range(20)
    ]
    first = select_train_subset(rows, 7, seed=42)
    second = select_train_subset(rows, 7, seed=42)
    assert [row["block_id"] for row in first] == [row["block_id"] for row in second]
    assert len(first) == 7
    other = select_train_subset(rows, 7, seed=1)
    assert [row["block_id"] for row in other] != [row["block_id"] for row in first]
    assert select_train_subset(rows, 100, seed=42) == rows
    assert train_subset_manifest_records(first)[0].keys() == {
        "pmid",
        "table_id",
        "block_id",
        "n_peaks_in_grid",
    }
    try:
        select_train_subset(rows, 0, seed=42)
    except ValueError as error:
        assert "at least 1" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_constant_lr_schedule_skips_warmup():
    layer = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-4)
    scheduled = learning_rate_schedule(optimizer, "constant", total_steps=30)
    assert scheduled is optimizer
    warmed = learning_rate_schedule(optimizer, "linear_warmup", total_steps=30)
    assert warmed["optimizer"] is optimizer
    assert warmed["lr_scheduler"]["interval"] == "step"
    try:
        learning_rate_schedule(optimizer, "cosine", total_steps=10)
    except ValueError as error:
        assert "cosine" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_build_callbacks_omits_early_stopping_when_disabled(tmp_path):
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    from scripts.train_text2brain import build_callbacks, write_train_subset_manifest
    from src.training.datamodule import Text2BrainDataModule

    default_callbacks = build_callbacks(TrainConfig(), tmp_path)
    assert any(isinstance(callback, EarlyStopping) for callback in default_callbacks)
    disabled = build_callbacks(TrainConfig(disable_early_stopping=True), tmp_path)
    assert all(not isinstance(callback, EarlyStopping) for callback in disabled)
    checkpoints = [
        callback for callback in disabled if isinstance(callback, ModelCheckpoint)
    ]
    assert len(checkpoints) == 3
    assert all(callback.save_last is False for callback in checkpoints)
    latest = [callback for callback in checkpoints if callback.monitor is None]
    assert len(latest) == 1
    assert latest[0].save_top_k == 1
    assert latest[0]._enable_version_counter is False

    datamodule = Text2BrainDataModule(TrainConfig(train_subset_size=2), tmp_path)
    datamodule.train_rows = [
        {"pmid": 1, "table_id": "t", "block_id": "a", "n_peaks_in_grid": 1},
        {"pmid": 2, "table_id": "t", "block_id": "b", "n_peaks_in_grid": 51},
    ]
    write_train_subset_manifest(datamodule, tmp_path)
    manifest = (tmp_path / "train_subset.jsonl").read_text(encoding="utf-8")
    assert '"n_peaks_in_grid": 1' in manifest
    assert '"n_peaks_in_grid": 51' in manifest


def test_join_blocks_to_maps_keeps_text_and_existing_npy(tmp_path):
    maps_root = tmp_path / "maps"
    npy_path = maps_root / "1" / "t1__block_a.npy"
    npy_path.parent.mkdir(parents=True)
    volume = np.ones((40, 48, 40), dtype=np.float32)
    volume[0, 0, 0] = 2.0
    np.save(npy_path, volume)

    blocks = [
        {
            "pmid": 1,
            "table_id": "t1",
            "block_id": "block_a",
            "split": "train",
            "text": "Faces greater than shapes.",
        },
        {
            "pmid": 1,
            "table_id": "t1",
            "block_id": "block_b",
            "split": "train",
            "text": "",
        },
        {
            "pmid": 2,
            "table_id": "t2",
            "block_id": "missing",
            "split": "train",
            "text": "Has text but no map.",
        },
    ]
    index_rows = [
        {
            "pmid": 1,
            "table_id": "t1",
            "block_id": "block_a",
            "npy_path": "1/t1__block_a.npy",
            "n_peaks_in_grid": 4,
        },
    ]
    joined = join_blocks_to_maps(blocks, index_rows, maps_root, split="train")
    assert len(joined) == 1
    assert joined[0]["text"] == "Faces greater than shapes."
    assert joined[0]["n_peaks_in_grid"] == 4

    joined[0]["input_ids"] = [101, 2782, 102]
    input_ids, attention_mask, loaded = ActivationMapDataset(joined)[0]
    assert input_ids.tolist() == [101, 2782, 102]
    assert attention_mask.tolist() == [1, 1, 1]
    assert loaded.shape == (1, 40, 48, 40)
    assert float(loaded.max()) == 1.0


def test_collate_pads_to_longest_ids_in_batch(tmp_path):
    maps_root = tmp_path / "maps"
    short_path = maps_root / "short.npy"
    long_path = maps_root / "long.npy"
    maps_root.mkdir(parents=True)
    np.save(short_path, np.ones((40, 48, 40), dtype=np.float32))
    np.save(long_path, np.ones((40, 48, 40), dtype=np.float32))

    rows = [
        {"input_ids": [101, 102], "npy_path": str(short_path)},
        {"input_ids": [101, 2782, 3618, 102], "npy_path": str(long_path)},
    ]
    dataset = ActivationMapDataset(rows)
    batch = collate_token_volume([dataset[0], dataset[1]])
    assert batch["input_ids"].shape == (2, 4)
    assert batch["attention_mask"].shape == (2, 4)
    assert batch["input_ids"][0].tolist() == [101, 102, 0, 0]
    assert batch["attention_mask"][0].tolist() == [1, 1, 0, 0]
    assert batch["input_ids"][1].tolist() == [101, 2782, 3618, 102]
    assert batch["attention_mask"][1].tolist() == [1, 1, 1, 1]
    assert batch["target"].shape == (2, 1, 40, 48, 40)


def test_build_loss_mse_and_pearson():
    loss_fn = build_loss("mse")
    prediction = torch.ones(2, 1, 4, 4, 4)
    target = torch.zeros(2, 1, 4, 4, 4)
    assert torch.isclose(loss_fn(prediction, target), torch.tensor(1.0))
    identical = mean_pearson_correlation(prediction, prediction)
    assert torch.isnan(identical) or torch.isclose(identical, torch.tensor(0.0))
    varied = mean_pearson_correlation(
        torch.arange(16, dtype=torch.float32).reshape(1, 1, 2, 2, 4),
        torch.arange(16, dtype=torch.float32).reshape(1, 1, 2, 2, 4),
    )
    assert torch.isclose(varied, torch.tensor(1.0), atol=1e-5)
    per_sample = pearson_correlations(
        torch.stack(
            [
                torch.arange(16, dtype=torch.float32).reshape(1, 2, 2, 4),
                torch.arange(16, dtype=torch.float32).flip(0).reshape(1, 2, 2, 4),
            ]
        ),
        torch.stack(
            [
                torch.arange(16, dtype=torch.float32).reshape(1, 2, 2, 4),
                torch.arange(16, dtype=torch.float32).reshape(1, 2, 2, 4),
            ]
        ),
    )
    assert per_sample.shape == (2,)
    assert torch.isclose(per_sample[0], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(per_sample[1], torch.tensor(-1.0), atol=1e-5)


def test_pearson_ignores_disagreement_outside_mask():
    prediction = torch.tensor(
        [[[[[1.0, 2.0], [3.0, 99.0]], [[4.0, 5.0], [6.0, 88.0]]]]],
        dtype=torch.float32,
    )
    target = torch.tensor(
        [[[[[1.0, 2.0], [3.0, 0.0]], [[4.0, 5.0], [6.0, 1.0]]]]],
        dtype=torch.float32,
    )
    brain_mask = torch.ones(2, 2, 2)
    brain_mask[0, 1, 1] = 0
    brain_mask[1, 1, 1] = 0
    masked = mean_pearson_correlation(prediction, target, brain_mask)
    unmasked = mean_pearson_correlation(prediction, target)
    assert torch.isclose(masked, torch.tensor(1.0), atol=1e-5)
    assert unmasked < 1.0


def test_brain_masked_mse_ignores_error_outside_mask():
    prediction = torch.zeros(1, 1, 2, 2, 2)
    target = torch.zeros(1, 1, 2, 2, 2)
    prediction[0, 0, 0, 0, 0] = 1.0
    prediction[0, 0, 1, 1, 1] = 5.0
    brain_mask = torch.zeros(2, 2, 2)
    brain_mask[0, 0, 0] = 1
    loss_fn = build_loss("brain_masked_mse")
    loss = loss_fn(prediction, target, brain_mask)
    assert torch.isclose(loss, torch.tensor(1.0))


def test_brain_masked_peak_weighted_mse_uses_mask_and_peak_weight():
    prediction = torch.zeros(1, 1, 2, 2, 2)
    target = torch.zeros(1, 1, 2, 2, 2)
    target[0, 0, 0, 0, 0] = 1.0
    prediction[0, 0, 1, 1, 1] = 5.0
    brain_mask = torch.zeros(2, 2, 2)
    brain_mask[0, 0, 0] = 1
    masked_mse = build_loss("brain_masked_mse")
    weighted = build_loss("brain_masked_peak_weighted_mse", peak_weight=10.0)
    zero_weight = build_loss("brain_masked_peak_weighted_mse", peak_weight=0.0)
    assert weighted(prediction, target, brain_mask) > masked_mse(
        prediction, target, brain_mask
    )
    assert torch.isclose(
        zero_weight(prediction, target, brain_mask),
        masked_mse(prediction, target, brain_mask),
    )


def test_peak_weighted_mse_upweights_peak_voxel():
    prediction = torch.zeros(1, 1, 2, 2, 2)
    target = torch.zeros(1, 1, 2, 2, 2)
    target[0, 0, 0, 0, 0] = 1.0
    mse = build_loss("mse")
    weighted = build_loss("peak_weighted_mse", peak_weight=10.0)
    zero_weight = build_loss("peak_weighted_mse", peak_weight=0.0)
    assert weighted(prediction, target) > mse(prediction, target)
    assert torch.isclose(zero_weight(prediction, target), mse(prediction, target))


def test_load_cropped_brain_mask_reads_npy_and_rejects_missing(tmp_path):
    mask_path = tmp_path / "brain_mask.npy"
    np.save(mask_path, np.ones((40, 48, 40), dtype=np.float32))
    loaded = load_cropped_brain_mask(mask_path)
    assert loaded.dtype == torch.bool
    assert loaded.shape == (40, 48, 40)
    assert bool(loaded.all())
    try:
        load_cropped_brain_mask(tmp_path / "missing.npy")
    except FileNotFoundError as error:
        assert "Rebuild activation maps" in str(error)
    else:
        raise AssertionError("expected FileNotFoundError")
