"""Training config, map joining, batch collate, and MSE wiring."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.maps.activation_volume import CROP_SHAPE
from src.models.text2brain_model import Text2BrainModel, mean_pool_token_embeddings
from src.training.config import (
    TrainConfig,
    experiment_run_dir,
    load_train_config,
    merge_train_config,
    resolve_resume_checkpoint,
)
from src.training.datamodule import (
    ActivationMapDataset,
    Text2BrainDataModule,
    collate_token_volume,
    join_blocks_to_maps,
    mask_whole_words,
    select_train_subset,
    swap_training_text_across_papers,
    train_subset_manifest_records,
    whole_word_spans,
)
from src.training.lightning_module import (
    BrainMaskedPeakWeightedMSECorrLoss,
    PeakWeightedMSECorrLoss,
    Text2BrainLightningModule,
    build_loss,
    learning_rate_schedule,
    load_cropped_brain_mask,
)
from src.training.metrics import (
    differentiable_mean_pearson_correlation,
    mean_pearson_correlation,
    pearson_correlations,
)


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
    assert config.freeze_encoder is False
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
    assert shipped.freeze_encoder is False
    assert shipped.peak_weight == 10.0
    assert shipped.output_activation == "none"
    assert shipped.experiment_name == "default"
    assert shipped.dataset == "v4_short_query"
    assert (
        shipped.brain_mask_path
        == "data/v4_short_query/processed/activation_maps/brain_mask.npy"
    )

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


def test_differentiable_pearson_has_finite_grad_on_flat_prediction():
    prediction = torch.zeros(2, 1, 4, 4, 4, requires_grad=True)
    target = torch.arange(128, dtype=torch.float32).reshape(2, 1, 4, 4, 4)
    brain_mask = torch.ones(4, 4, 4, dtype=torch.bool)
    correlation = differentiable_mean_pearson_correlation(
        prediction, target, brain_mask
    )
    correlation.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_brain_masked_peak_weighted_mse_corr_ignores_outside_brain():
    target = torch.zeros(1, 1, 2, 2, 2)
    target[0, 0, 0, 0, 0] = 1.0
    target[0, 0, 0, 0, 1] = 0.5
    clean = torch.zeros(1, 1, 2, 2, 2)
    clean[0, 0, 0, 0, 0] = 1.0
    clean[0, 0, 0, 0, 1] = 0.5
    outside = clean.clone()
    outside[0, 0, 1, 1, 1] = 25.0
    brain_mask = torch.zeros(2, 2, 2)
    brain_mask[0, 0, 0] = 1
    brain_mask[0, 0, 1] = 1
    loss_fn = build_loss(
        "brain_masked_peak_weighted_mse_corr", peak_weight=10.0, corr_weight=0.01
    )
    assert isinstance(loss_fn, BrainMaskedPeakWeightedMSECorrLoss)
    clean_loss = loss_fn(clean, target, brain_mask)
    outside_loss = loss_fn(outside, target, brain_mask)
    assert torch.isclose(clean_loss, outside_loss)
    unmasked = build_loss("peak_weighted_mse_corr", peak_weight=10.0, corr_weight=0.01)
    assert unmasked(outside, target, brain_mask) > unmasked(clean, target, brain_mask)

    missed_peak = torch.zeros(1, 1, 2, 2, 2, requires_grad=True)
    weighted = build_loss(
        "brain_masked_peak_weighted_mse_corr", peak_weight=10.0, corr_weight=0.0
    )
    plain = build_loss(
        "brain_masked_peak_weighted_mse_corr", peak_weight=0.0, corr_weight=0.0
    )
    assert weighted(missed_peak, target, brain_mask) > plain(missed_peak, target, brain_mask)

    noisy = outside.clone().requires_grad_(True)
    noisy_loss = loss_fn(noisy, target, brain_mask)
    noisy_loss.backward()
    assert torch.isfinite(noisy_loss)
    assert noisy.grad is not None
    assert torch.isfinite(noisy.grad).all()
    assert noisy.grad[0, 0, 1, 1, 1].item() == 0.0


def test_freeze_encoder_keeps_scibert_out_of_training(tmp_path, monkeypatch):
    class FakeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 768)

        def forward(self, input_ids, attention_mask=None):
            del input_ids, attention_mask
            return SimpleNamespace(pooler_output=torch.zeros(1, 768))

    monkeypatch.setattr(
        "src.models.text2brain_model.transformers.BertModel.from_pretrained",
        lambda *_args, **_kwargs: FakeEncoder(),
    )
    mask_path = tmp_path / "brain_mask.npy"
    np.save(mask_path, np.ones(CROP_SHAPE, dtype=np.float32))

    def build_module(freeze_encoder: bool) -> Text2BrainLightningModule:
        module = Text2BrainLightningModule(
            TrainConfig(
                freeze_encoder=freeze_encoder,
                lr_schedule="constant",
                brain_mask_path=str(mask_path),
            )
        )
        module.trainer = SimpleNamespace(estimated_stepping_batches=4)
        return module

    frozen = build_module(True)
    frozen.train()
    assert frozen.model.freeze_encoder is True
    assert not frozen.model.encoder.training
    assert frozen.model.fc.training
    assert all(
        not parameter.requires_grad for parameter in frozen.model.encoder.parameters()
    )
    frozen_optimizer = frozen.configure_optimizers()
    frozen_ids = {
        id(parameter)
        for group in frozen_optimizer.param_groups
        for parameter in group["params"]
    }
    encoder_ids = {id(parameter) for parameter in frozen.model.encoder.parameters()}
    decoder_ids = {id(parameter) for parameter in frozen.model.decoder.parameters()}
    assert encoder_ids.isdisjoint(frozen_ids)
    assert decoder_ids <= frozen_ids

    trainable = build_module(False)
    trainable.train()
    assert trainable.model.encoder.training
    assert any(
        parameter.requires_grad for parameter in trainable.model.encoder.parameters()
    )
    trainable_optimizer = trainable.configure_optimizers()
    trainable_ids = {
        id(parameter)
        for group in trainable_optimizer.param_groups
        for parameter in group["params"]
    }
    assert all(
        id(parameter) in trainable_ids
        for parameter in trainable.model.encoder.parameters()
    )


def test_peak_weighted_mse_corr_backward_is_finite():
    prediction = torch.zeros(1, 1, 2, 2, 2, requires_grad=True)
    target = torch.zeros(1, 1, 2, 2, 2)
    target[0, 0, 0, 0, 0] = 1.0
    brain_mask = torch.ones(2, 2, 2, dtype=torch.bool)
    loss_fn = build_loss("peak_weighted_mse_corr", peak_weight=10.0, corr_weight=0.01)
    assert isinstance(loss_fn, PeakWeightedMSECorrLoss)
    loss = loss_fn(prediction, target, brain_mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_train_config_defaults_corr_weight_and_variants():
    config = TrainConfig()
    assert config.corr_weight == 0.01
    assert config.use_text_variants is False
    assert config.encoder_pooling == "pooler"
    assert config.unfreeze_encoder_last_n_layers is None


def test_mean_pool_token_embeddings_ignores_padding():
    token_embeddings = torch.tensor(
        [
            [[1.0, 3.0], [5.0, 7.0], [100.0, 100.0]],
            [[2.0, 4.0], [9.0, 9.0], [9.0, 9.0]],
        ]
    )
    attention_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    pooled = mean_pool_token_embeddings(token_embeddings, attention_mask)
    expected = torch.tensor([[3.0, 5.0], [2.0, 4.0]])
    assert torch.allclose(pooled, expected)


def _fake_scibert(n_blocks: int = 4):
    class FakeTransformerBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = torch.nn.Linear(4, 4)
            self.feed_forward = torch.nn.Linear(4, 4)

    class FakeBertEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.ModuleList(
                [FakeTransformerBlock() for _ in range(n_blocks)]
            )

    class FakeBert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = torch.nn.Embedding(8, 4)
            self.encoder = FakeBertEncoder()
            self.pooler = torch.nn.Linear(4, 768)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            batch_size, sequence_length = input_ids.shape
            positions = torch.arange(sequence_length, dtype=torch.float32).view(
                1, sequence_length, 1
            )
            hidden = positions + input_ids.unsqueeze(-1).float()
            hidden = hidden.expand(batch_size, sequence_length, 768).contiguous()
            return SimpleNamespace(
                last_hidden_state=hidden,
                pooler_output=torch.full((batch_size, 768), 7.0),
            )

    return FakeBert()


def test_mean_pooling_reaches_the_projection_and_ignores_padding(monkeypatch):
    monkeypatch.setattr(
        "src.models.text2brain_model.transformers.BertModel.from_pretrained",
        lambda *_args, **_kwargs: _fake_scibert(),
    )
    model = Text2BrainModel(
        out_channels=1,
        fc_channels=1,
        decoder_filters=4,
        pretrained_bert_dir="fake",
        drop_p=0.0,
        decoder_input_shape=[1, 1, 1],
        encoder_pooling="mean",
    )
    captured = []
    original_forward = model.fc.forward

    def capture(embedding):
        captured.append(embedding.detach().clone())
        return original_forward(embedding)

    model.fc.forward = capture
    input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    model(input_ids, attention_mask)
    hidden = model.encoder(input_ids, attention_mask).last_hidden_state
    expected = mean_pool_token_embeddings(hidden, attention_mask)
    assert torch.allclose(captured[0], expected)


def test_unfreeze_last_blocks_keeps_lower_blocks_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.models.text2brain_model.transformers.BertModel.from_pretrained",
        lambda *_args, **_kwargs: _fake_scibert(4),
    )
    mask_path = tmp_path / "brain_mask.npy"
    np.save(mask_path, np.ones(CROP_SHAPE, dtype=np.float32))

    def build_module(encoder_pooling: str) -> Text2BrainLightningModule:
        module = Text2BrainLightningModule(
            TrainConfig(
                encoder_pooling=encoder_pooling,
                unfreeze_encoder_last_n_layers=2,
                lr_schedule="constant",
                brain_mask_path=str(mask_path),
                fc_channels=1,
                decoder_filters=4,
                decoder_input_shape=[1, 1, 1],
            )
        )
        module.trainer = SimpleNamespace(estimated_stepping_batches=4)
        return module

    pooled = build_module("pooler")
    pooled.train()
    encoder = pooled.model.encoder
    blocks = list(encoder.encoder.layer)
    assert not encoder.embeddings.training
    assert all(not parameter.requires_grad for parameter in encoder.embeddings.parameters())
    assert all(not blocks[index].training for index in (0, 1))
    assert all(blocks[index].training for index in (2, 3))
    assert encoder.pooler.training
    assert all(parameter.requires_grad for parameter in encoder.pooler.parameters())
    assert all(parameter.requires_grad for parameter in blocks[2].parameters())
    assert all(not parameter.requires_grad for parameter in blocks[0].parameters())
    optimizer = pooled.configure_optimizers()
    trained_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    trainable_encoder_ids = {
        id(parameter)
        for parameter in encoder.parameters()
        if parameter.requires_grad
    }
    frozen_encoder_ids = {
        id(parameter)
        for parameter in encoder.parameters()
        if not parameter.requires_grad
    }
    assert trainable_encoder_ids <= trained_ids
    assert frozen_encoder_ids.isdisjoint(trained_ids)

    averaged = build_module("mean")
    averaged.train()
    assert not averaged.model.encoder.pooler.training
    assert all(
        not parameter.requires_grad
        for parameter in averaged.model.encoder.pooler.parameters()
    )
    mean_optimizer = averaged.configure_optimizers()
    mean_trained_ids = {
        id(parameter)
        for group in mean_optimizer.param_groups
        for parameter in group["params"]
    }
    assert all(
        id(parameter) not in mean_trained_ids
        for parameter in averaged.model.encoder.pooler.parameters()
    )


def test_dataset_samples_a_variant_only_when_asked(tmp_path, monkeypatch):
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.ones((40, 48, 40), dtype=np.float32))
    monkeypatch.setattr(
        "src.training.datamodule.torch.randint",
        lambda _high, _size: torch.tensor([1]),
    )
    rows = [
        {
            "input_ids": [1, 2],
            "variant_input_ids": [[1, 2], [3, 4, 5]],
            "npy_path": str(map_path),
        }
    ]
    sampled = ActivationMapDataset(rows, sample_variants=True)
    original = ActivationMapDataset(rows, sample_variants=False)
    assert sampled[0][0].tolist() == [3, 4, 5]
    assert original[0][0].tolist() == [1, 2]


def test_whole_word_spans_group_wordpiece_pieces():
    assert whole_word_spans(
        ["[CLS]", "amy", "##gda", "##la", "left", "[SEP]"]
    ) == [(1, 4), (4, 5)]


def test_mask_whole_words_replaces_a_chosen_word_and_keeps_special_tokens(monkeypatch):
    token_ids = [101, 10, 11, 12, 20, 102]
    word_spans = [(1, 4), (4, 5)]
    monkeypatch.setattr(
        "src.training.datamodule.torch.rand",
        lambda _size: torch.tensor([0.0, 0.9]),
    )
    masked = mask_whole_words(
        token_ids,
        word_spans,
        mask_probability=0.1,
        mask_token_id=103,
    )
    assert masked == [101, 103, 103, 103, 20, 102]
    assert token_ids == [101, 10, 11, 12, 20, 102]

    unchanged = mask_whole_words(
        token_ids,
        word_spans,
        mask_probability=0.0,
        mask_token_id=103,
    )
    assert unchanged == token_ids

    monkeypatch.setattr(
        "src.training.datamodule.torch.rand",
        lambda size: torch.zeros(size),
    )
    fully_chosen = mask_whole_words(
        token_ids,
        word_spans,
        mask_probability=0.1,
        mask_token_id=103,
    )
    assert fully_chosen == token_ids


def test_dataset_masks_the_sampled_variant(tmp_path, monkeypatch):
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.ones((40, 48, 40), dtype=np.float32))
    monkeypatch.setattr(
        "src.training.datamodule.torch.randint",
        lambda _high, _size: torch.tensor([1]),
    )
    monkeypatch.setattr(
        "src.training.datamodule.torch.rand",
        lambda _size: torch.tensor([0.0, 0.9]),
    )
    original_ids = [101, 1, 102]
    variant_ids = [101, 10, 11, 12, 20, 102]
    rows = [
        {
            "input_ids": original_ids,
            "word_spans": [(1, 2)],
            "variant_input_ids": [original_ids, variant_ids],
            "variant_word_spans": [[(1, 2)], [(1, 4), (4, 5)]],
            "npy_path": str(map_path),
        }
    ]
    masked = ActivationMapDataset(
        rows,
        sample_variants=True,
        whole_word_mask_probability=0.1,
        mask_token_id=103,
    )
    plain = ActivationMapDataset(rows, sample_variants=True)
    assert masked[0][0].tolist() == [101, 103, 103, 103, 20, 102]
    assert plain[0][0].tolist() == variant_ids
    assert variant_ids == [101, 10, 11, 12, 20, 102]


def test_datamodule_rejects_variants_with_title_only(tmp_path):
    module = Text2BrainDataModule(
        TrainConfig(use_text_variants=True, input_text_mode="title-only"),
        tmp_path,
    )
    try:
        module.setup()
    except ValueError as error:
        assert "title-only" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_datamodule_rejects_training_rows_without_variants(tmp_path):
    processed = tmp_path / "data" / "processed"
    maps_root = processed / "activation_maps"
    maps_root.mkdir(parents=True)
    np.save(maps_root / "map.npy", np.ones((2, 2, 2), dtype=np.float32))
    blocks_path = processed / "experiment_blocks.jsonl"
    index_path = maps_root / "index.jsonl"
    blocks_path.write_text(
        json.dumps(
            {
                "pmid": 1,
                "table_id": "t",
                "block_id": "b",
                "split": "train",
                "text": "faces greater than houses",
                "text_variants": ["faces greater than houses"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    index_path.write_text(
        json.dumps(
            {
                "pmid": 1,
                "table_id": "t",
                "block_id": "b",
                "npy_path": "map.npy",
                "n_peaks_in_grid": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    module = Text2BrainDataModule(
        TrainConfig(
            use_text_variants=True,
            experiment_blocks_path="data/processed/experiment_blocks.jsonl",
            activation_index_path="data/processed/activation_maps/index.jsonl",
            activation_maps_root="data/processed/activation_maps",
        ),
        tmp_path,
    )
    try:
        module.setup()
    except ValueError as error:
        assert "more than one text variant" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_shuffle_train_text_moves_variants_and_leaves_other_splits(tmp_path):
    processed = tmp_path / "data" / "processed"
    maps_root = processed / "activation_maps"
    maps_root.mkdir(parents=True)
    np.save(maps_root / "map.npy", np.ones((2, 2, 2), dtype=np.float32))
    blocks = []
    index_rows = []
    for pmid, block_ids, split in (
        (1, ("a", "b"), "train"),
        (2, ("c",), "train"),
        (3, ("d",), "train"),
        (4, ("e",), "val"),
        (5, ("f",), "test"),
    ):
        for block_id in block_ids:
            sentence = f"paper {pmid} block {block_id}"
            blocks.append(
                {
                    "pmid": pmid,
                    "table_id": "t",
                    "block_id": block_id,
                    "split": split,
                    "text": sentence,
                    "text_variants": [sentence, f"paraphrase {sentence}"],
                }
            )
            index_rows.append(
                {
                    "pmid": pmid,
                    "table_id": "t",
                    "block_id": block_id,
                    "npy_path": "map.npy",
                    "n_peaks_in_grid": 1,
                }
            )
    (processed / "experiment_blocks.jsonl").write_text(
        "".join(json.dumps(block) + "\n" for block in blocks),
        encoding="utf-8",
    )
    (maps_root / "index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in index_rows),
        encoding="utf-8",
    )
    config = TrainConfig(
        seed=42,
        shuffle_train_text=True,
        experiment_blocks_path="data/processed/experiment_blocks.jsonl",
        activation_index_path="data/processed/activation_maps/index.jsonl",
        activation_maps_root="data/processed/activation_maps",
    )
    rows = Text2BrainDataModule(config, tmp_path).load_split_rows()
    originals = {
        (block["pmid"], block["block_id"]): block
        for block in blocks
    }
    for row in rows["train"]:
        identity = (row["pmid"], row["block_id"])
        original = originals[identity]
        assert row["npy_path"].endswith("map.npy")
        assert row["text"] != original["text"]
        assert row["text_variants"][0] == row["text"]
        assert row["text_variants"][1] == f"paraphrase {row['text']}"
        assert not row["text"].startswith(f"paper {row['pmid']} ")
    assert rows["val"][0]["text"] == "paper 4 block e"
    assert rows["val"][0]["text_variants"][1] == "paraphrase paper 4 block e"
    assert rows["test"][0]["text"] == "paper 5 block f"
    repeated = swap_training_text_across_papers(
        [
            {
                "pmid": row["pmid"],
                "text": originals[(row["pmid"], row["block_id"])]["text"],
                "text_variants": originals[(row["pmid"], row["block_id"])]["text_variants"],
            }
            for row in rows["train"]
        ],
        seed=42,
    )
    assert [row["text"] for row in repeated] == [row["text"] for row in rows["train"]]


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
