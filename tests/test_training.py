"""Training config, map joining, batch collate, and MSE wiring."""

from pathlib import Path

import numpy as np
import torch

from src.training.config import TrainConfig, load_train_config, resolve_resume_checkpoint
from src.training.datamodule import (
    ActivationMapDataset,
    collate_token_volume,
    join_blocks_to_maps,
)
from src.training.lightning_module import build_loss
from src.training.metrics import mean_pearson_correlation


def test_load_train_config_defaults_and_json(tmp_path):
    config = TrainConfig()
    assert config.seed == 42
    assert config.batch_size == 16
    assert config.epochs == 200
    assert config.early_stopping_patience == 20
    assert config.loss_name == "mse"
    assert config.decoder_input_shape == [4, 5, 4]
    shipped = load_train_config(
        Path(__file__).resolve().parents[1] / "configs/train_text2brain.json"
    )
    assert shipped.pretrained_bert_dir == "allenai/scibert_scivocab_uncased"
    assert shipped.epochs == 200
    assert shipped.early_stopping_patience == 20

    path = tmp_path / "train.json"
    path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    loaded = load_train_config(path)
    assert loaded.encoder_learning_rate == 1e-5
    assert loaded.decoder_learning_rate == 3e-2


def test_resolve_resume_checkpoint_prefers_explicit_then_last(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    last_ckpt = checkpoint_dir / "last.ckpt"
    last_ckpt.write_bytes(b"")
    assert resolve_resume_checkpoint(checkpoint_dir) == last_ckpt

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
        {"pmid": 1, "table_id": "t1", "block_id": "block_a", "npy_path": "1/t1__block_a.npy"},
    ]
    joined = join_blocks_to_maps(blocks, index_rows, maps_root, split="train")
    assert len(joined) == 1
    assert joined[0]["text"] == "Faces greater than shapes."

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
