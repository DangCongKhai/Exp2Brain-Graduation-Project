"""Learning-curve and correlation-distribution helpers."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.utilities import (
    eval_dataloader_for_split,
    find_best_corr_checkpoint,
    find_latest_metrics_csv,
    plot_correlation_distribution,
    plot_learning_curves,
    score_split_correlations,
    summarize_correlations,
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
    assert find_best_corr_checkpoint(tmp_path) == best_corr
    assert find_latest_metrics_csv(tmp_path / "missing") is None
    assert find_best_corr_checkpoint(tmp_path / "missing") is None


def test_plot_learning_curves_and_correlation_distribution(tmp_path):
    metrics = pd.DataFrame(
        [
            {"epoch": 0, "train/mse": 0.4, "train/corr": 0.01, "val/mse": np.nan, "val/corr": np.nan},
            {"epoch": 0, "train/mse": np.nan, "train/corr": np.nan, "val/mse": 0.3, "val/corr": 0.05},
            {"epoch": 1, "train/mse": 0.2, "train/corr": 0.08, "val/mse": np.nan, "val/corr": np.nan},
            {"epoch": 1, "train/mse": np.nan, "train/corr": np.nan, "val/mse": 0.15, "val/corr": 0.12},
        ]
    )
    curves_path = tmp_path / "learning_curves.png"
    figure = plot_learning_curves(metrics, title="none_mse", output_path=curves_path)
    assert curves_path.exists()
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
