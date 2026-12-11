"""Learning-curve and correlation-distribution helpers."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.config import TrainConfig
from src.training.utilities import (
    SplitCorrelationSummary,
    SplitPredictionRange,
    assert_saved_epoch_matches_log,
    checkpoint_output_dir,
    count_peak_bins,
    eval_dataloader_for_split,
    find_best_corr_checkpoint,
    find_last_checkpoint,
    find_latest_metrics_csv,
    find_named_checkpoint,
    format_loss_title,
    group_correlations_by_peak_count,
    plot_correlation_by_peak_count,
    plot_correlation_distribution,
    plot_learning_curves,
    plot_predicted_maps,
    predict_text_samples,
    score_split,
    score_split_correlations,
    summarize_correlations,
    write_experiment_summary_tables,
    zero_outside_brain_for_plot,
)


def test_find_latest_metrics_and_best_corr_checkpoint(tmp_path):
    older = tmp_path / "logs" / "version_2"
    newer = tmp_path / "logs" / "version_10"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    (older / "metrics.csv").write_text("epoch,val/mse\n0,1\n", encoding="utf-8")
    (newer / "metrics.csv").write_text("epoch,val/mse\n1,0.5\n", encoding="utf-8")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "best-mse-epoch=1.ckpt").write_bytes(b"mse")
    best_corr = checkpoints / "best-corr-epoch=3-val_corr=0.12.ckpt"
    best_corr.write_bytes(b"corr")

    assert find_latest_metrics_csv(tmp_path) == newer / "metrics.csv"
    earlier = checkpoints / "last-epoch=003.ckpt"
    latest = checkpoints / "last-epoch=010.ckpt"
    earlier.write_bytes(b"early")
    latest.write_bytes(b"latest")
    assert find_best_corr_checkpoint(tmp_path) == best_corr
    assert find_last_checkpoint(tmp_path) == latest
    assert find_named_checkpoint(tmp_path, "last") == latest
    assert find_named_checkpoint(tmp_path, "best-corr") == best_corr
    assert checkpoint_output_dir(tmp_path, "best-corr") == tmp_path / "analysis"
    assert checkpoint_output_dir(tmp_path, "last") == tmp_path / "analysis"
    assert find_latest_metrics_csv(tmp_path / "missing") is None
    assert find_best_corr_checkpoint(tmp_path / "missing") is None
    assert find_last_checkpoint(tmp_path / "missing") is None


def test_saved_epoch_must_match_the_last_logged_epoch():
    assert_saved_epoch_matches_log(908, 908)
    try:
        assert_saved_epoch_matches_log(165, 908)
    except RuntimeError as error:
        assert "165" in str(error)
        assert "908" in str(error)
    else:
        raise AssertionError("expected RuntimeError")


def test_plot_learning_curves_and_correlation_distribution(tmp_path):
    metrics = pd.DataFrame(
        [
            {"epoch": 2, "train/loss": 0.4, "train/corr": 0.01, "val/loss": np.nan, "val/corr": np.nan},
            {"epoch": 2, "train/loss": np.nan, "train/corr": np.nan, "val/loss": 0.3, "val/corr": 0.05},
            {"epoch": 3, "train/loss": 0.2, "train/corr": 0.08, "val/loss": np.nan, "val/corr": np.nan},
            {"epoch": 3, "train/loss": np.nan, "train/corr": np.nan, "val/loss": 0.15, "val/corr": 0.12},
        ]
    )
    curves_path = tmp_path / "learning_curves.png"
    config = TrainConfig(
        experiment_name="hybrid_test",
        loss_name="peak_weighted_mse_corr",
        peak_weight=10.0,
        corr_weight=0.01,
    )
    figure = plot_learning_curves(
        metrics, title="hybrid_test", config=config, output_path=curves_path
    )
    assert curves_path.exists()
    assert figure.axes[0].get_title() == (
        "Peak-weighted MSE + Corr (peak_weight=10, corr_weight=0.01)"
    )
    assert figure.axes[0].get_ylabel() == "Loss"
    figure.clf()

    correlations = np.array([-0.1, 0.0, 0.2, 0.4, 0.4])
    dist_path = tmp_path / "corr.png"
    dist_figure = plot_correlation_distribution(
        correlations, title="train Pearson r", output_path=dist_path
    )
    assert dist_path.exists()
    dist_figure.clf()
    summary = summarize_correlations(
        correlations, experiment_name="none_mse", split="train"
    )
    assert summary.n_samples == 5
    assert abs(summary.mean - float(np.mean(correlations))) < 1e-9
    assert abs(summary.median - float(np.median(correlations))) < 1e-9
    assert abs(summary.min - float(np.min(correlations))) < 1e-9
    assert abs(summary.max - float(np.max(correlations))) < 1e-9


def test_count_peak_bins_uses_the_same_groups_as_the_plot():
    counts = np.array([1, 1, 2, 6, 51, 0])
    tallies = dict(count_peak_bins(counts))
    assert tallies == {"<1": 1, "1": 2, "2": 1, "6-10": 1, "51+": 1}


def test_plot_correlation_by_peak_count(tmp_path):
    correlations = np.array([0.1, 0.2, 0.8, 0.9, 0.4])
    peak_counts = np.array([1, 1, 12, 60, 7])
    groups = group_correlations_by_peak_count(correlations, peak_counts)
    assert [label for label, _ in groups] == ["1", "6-10", "11-20", "51+"]
    assert groups[0][1].size == 2

    output_path = tmp_path / "correlation_by_peak_count.png"
    figure = plot_correlation_by_peak_count(
        correlations,
        peak_counts,
        title="train",
        output_path=output_path,
    )
    assert output_path.exists()
    tick_labels = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
    assert tick_labels[0] == "1\nn=2"
    assert "51+\nn=1" in tick_labels
    figure.clf()

    try:
        group_correlations_by_peak_count(correlations, peak_counts[:3])
    except ValueError as error:
        assert "same length" in str(error)
    else:
        raise AssertionError("expected a length mismatch to raise ValueError")


def test_eval_dataloader_for_split_does_not_shuffle_train():
    class DummyDataModule:
        def __init__(self):
            self.train_rows = [{"split": "train"}]
            self.val_rows = [{"split": "val"}]
            self.test_rows = [{"split": "test"}]
            self.calls: list[tuple[str, bool]] = []

        def _dataloader(self, rows, *, shuffle):
            self.calls.append((rows[0]["split"], shuffle))
            return rows

    datamodule = DummyDataModule()
    eval_dataloader_for_split(datamodule, "train")
    eval_dataloader_for_split(datamodule, "test")
    assert datamodule.calls == [("train", False), ("test", False)]


def test_score_split_correlations_returns_one_value_per_sample():
    class TinyModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            del attention_mask
            batch_size = input_ids.shape[0]
            ramp = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 2, 2)
            return ramp.expand(batch_size, -1, -1, -1, -1)

    class TinyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyModel()
            self.brain_mask = None
            self.unused = torch.nn.Parameter(torch.zeros(1))

    ramp = torch.arange(8, dtype=torch.float32)
    target = ramp.reshape(1, 1, 2, 2, 2).repeat(3, 1, 1, 1, 1)
    target[2] = ramp.flip(0).reshape(1, 2, 2, 2)
    dataset = TensorDataset(
        torch.ones(3, 2, dtype=torch.long),
        torch.ones(3, 2, dtype=torch.long),
        target,
    )

    def collate(batch):
        input_ids, attention_mask, volumes = zip(*batch)
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "target": torch.stack(volumes),
        }

    dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate)
    correlations = score_split_correlations(TinyModule(), dataloader)
    assert correlations.shape == (3,)
    assert np.isclose(correlations[0], 1.0)
    assert np.isclose(correlations[1], 1.0)
    assert np.isclose(correlations[2], -1.0)
    _, prediction_range = score_split(
        TinyModule(),
        dataloader,
        experiment_name="none_mse",
        split="train",
    )
    assert prediction_range.n_samples == 3
    assert np.isclose(prediction_range.min, 0.0)
    assert np.isclose(prediction_range.max, 7.0)
    assert np.isclose(prediction_range.mean, 3.5)


def test_write_experiment_summary_tables(tmp_path):
    correlation_rows = [
        SplitCorrelationSummary(
            experiment_name="none_mse",
            split="train",
            n_samples=5,
            mean=0.2,
            median=0.1,
            min=-0.1,
            max=0.5,
        ),
        SplitCorrelationSummary(
            experiment_name="none_mse",
            split="test",
            n_samples=2,
            mean=0.1,
            median=0.1,
            min=0.0,
            max=0.2,
        ),
        SplitCorrelationSummary(
            experiment_name="sigmoid_mse",
            split="train",
            n_samples=1,
            mean=0.3,
            median=0.3,
            min=0.3,
            max=0.3,
        ),
    ]
    prediction_rows = [
        SplitPredictionRange(
            experiment_name="none_mse",
            split="train",
            n_samples=5,
            min=0.0,
            max=1.0,
            mean=0.2,
        ),
        SplitPredictionRange(
            experiment_name="none_mse",
            split="test",
            n_samples=2,
            min=-0.1,
            max=0.4,
            mean=0.05,
        ),
        SplitPredictionRange(
            experiment_name="sigmoid_mse",
            split="train",
            n_samples=1,
            min=0.0,
            max=0.5,
            mean=0.2,
        ),
    ]
    correlation_path, prediction_path = write_experiment_summary_tables(
        correlation_rows, prediction_rows, tmp_path
    )
    correlation_table = pd.read_csv(correlation_path)
    prediction_table = pd.read_csv(prediction_path)
    assert list(correlation_table.columns) == [
        "experiment_name",
        "train_n",
        "train_mean",
        "train_median",
        "train_min",
        "train_max",
        "test_n",
        "test_mean",
        "test_median",
        "test_min",
        "test_max",
    ]
    assert list(prediction_table.columns) == [
        "experiment_name",
        "train_min",
        "train_max",
        "train_mean",
        "test_min",
        "test_max",
        "test_mean",
    ]
    none_mse = correlation_table.set_index("experiment_name").loc["none_mse"]
    assert none_mse["train_n"] == 5
    assert none_mse["test_max"] == 0.2
    sigmoid = prediction_table.set_index("experiment_name").loc["sigmoid_mse"]
    assert sigmoid["train_max"] == 0.5
    assert pd.isna(sigmoid["test_min"])


def test_plot_predicted_maps_and_predict_text_samples(tmp_path):
    volumes = np.zeros((2, 40, 48, 40), dtype=np.float32)
    volumes[0, 20, 24, 20] = 1.0
    volumes[1, 20, 24, 20] = 0.4
    output_path = tmp_path / "results"
    displays = plot_predicted_maps(
        volumes,
        ["False-belief tale vs mechanistic taile", "False-belief story vs mechanistic story"],
        output_path=output_path,
    )
    glass_brains = sorted(output_path.glob("*_glass_brain.png"))
    assert [path.name for path in glass_brains] == [
        "00_false_belief_tale_vs_mechanistic_taile_glass_brain.png",
        "01_false_belief_story_vs_mechanistic_story_glass_brain.png",
    ]
    assert len(displays) >= 2
    for display in displays:
        display.close()

    class TinyModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            del attention_mask
            batch_size = input_ids.shape[0]
            ramp = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 2, 2)
            return ramp.expand(batch_size, -1, -1, -1, -1)

    class TinyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyModel()
            self.unused = torch.nn.Parameter(torch.zeros(1))

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=True, truncation=True, max_length=512):
            del add_special_tokens, truncation, max_length
            return [101, hash(text) % 100, 102]

    predicted = predict_text_samples(
        TinyModule(),
        [{"text": "tale"}, {"text": "story"}],
        FakeTokenizer(),
    )
    assert predicted.shape == (2, 2, 2, 2)
    assert np.allclose(predicted[0], np.arange(8).reshape(2, 2, 2))


def test_format_loss_title_names_brain_masked_peak_weighted_correlation():
    config = TrainConfig(
        loss_name="brain_masked_peak_weighted_mse_corr",
        peak_weight=10.0,
        corr_weight=0.01,
    )
    assert format_loss_title(config) == (
        "Brain-masked peak-weighted MSE + Corr (peak_weight=10, corr_weight=0.01)"
    )


def test_plot_predicted_maps_zeros_voxels_outside_the_brain(tmp_path, monkeypatch):
    volumes = np.ones((1, 40, 48, 40), dtype=np.float32)
    brain_mask = np.zeros((40, 48, 40), dtype=np.float32)
    brain_mask[10, 12, 8] = 1.0
    masked = zero_outside_brain_for_plot(volumes, brain_mask)
    assert masked.shape == volumes.shape
    assert masked[0, 10, 12, 8] == 1.0
    assert masked.sum() == 1.0
    unchanged = zero_outside_brain_for_plot(volumes, None)
    assert np.allclose(unchanged, volumes)

    import nibabel as nib

    captured = []
    real_image = nib.Nifti1Image

    def capturing_image(data, affine, *args, **kwargs):
        array = np.asarray(data)
        if array.shape == (40, 48, 40):
            captured.append(array.copy())
        return real_image(data, affine, *args, **kwargs)

    monkeypatch.setattr(nib, "Nifti1Image", capturing_image)
    displays = plot_predicted_maps(
        volumes,
        ["masked peak"],
        output_path=tmp_path / "plots",
        brain_mask=brain_mask,
    )
    assert captured[0][10, 12, 8] == 1.0
    assert captured[0].sum() == 1.0
    assert (tmp_path / "plots" / "00_masked_peak_glass_brain.png").exists()
    for display in displays:
        display.close()
