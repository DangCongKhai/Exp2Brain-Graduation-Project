"""Text controls and checkpoint-labelled evaluation reports."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from PIL import Image

from scripts import analyze_experiments
from src.inventory import write_jsonl
from src.training.datamodule import CONTRAST_FIELDS, prepare_evaluation_text
from src.training.metrics import pearson_correlations_with_validity
from src.training.reporting import (
    migrate_saved_analysis,
    rebuild_correlation_summaries,
    write_per_sample_correlations,
)
from src.training.utilities import find_best_corr_checkpoint, summarize_correlations


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def original_rows(split="val"):
    return [
        {
            "pmid": paper,
            "table_id": "table1",
            "block_id": str(index),
            "split": split,
            "text": f"Contrast {index}",
            "paper_title": f"Paper {paper}",
            "npy_path": f"map{index}.npy",
            "n_peaks_in_grid": index + 1,
        }
        for index, paper in enumerate([1, 1, 2, 3, 3, 4])
    ]


def test_shuffle_is_a_reproducible_permutation_of_text_from_other_papers():
    rows = original_rows()
    original = [row.copy() for row in rows]
    settings = dict(split="val", text_mode="shuffled", shuffle_seed=42)
    shuffled = prepare_evaluation_text(rows, **settings)
    assert shuffled == prepare_evaluation_text(rows, **settings)
    assert rows == original
    source_text = {tuple(row[k] for k in CONTRAST_FIELDS): row["text"] for row in rows}
    source_ids = [tuple(row[f"source_{k}"] for k in CONTRAST_FIELDS) for row in shuffled]
    assert sorted(source_ids) == sorted(source_text)
    for source_id, target, assigned in zip(source_ids, rows, shuffled, strict=True):
        assert source_id[0] != target["pmid"]
        assert assigned["text"] == source_text[source_id]
        assert all(assigned[key] == target[key] for key in (*CONTRAST_FIELDS, "npy_path", "n_peaks_in_grid", "split"))
    with pytest.raises(ValueError, match="Cannot shuffle val across papers"):
        prepare_evaluation_text(rows[:3], **settings)
    with pytest.raises(ValueError, match="single validation or test split"):
        prepare_evaluation_text(rows, **{**settings, "split": "test"})


def test_title_mode_uses_one_title_per_paper_and_rejects_ambiguity():
    rows = original_rows()
    settings = dict(split="val", text_mode="title-only", shuffle_seed=42)
    rows[1]["paper_title"] = ""
    titles = prepare_evaluation_text(rows, **settings)
    assert [row["text"] for row in titles] == ["Paper 1", "Paper 1", "Paper 2", "Paper 3", "Paper 3", "Paper 4"]
    rows[1]["paper_title"] = "Conflicting"
    with pytest.raises(ValueError, match="Conflicting titles for PMID 1"):
        prepare_evaluation_text(rows, **settings)
    rows[1]["paper_title"] = rows[0]["paper_title"] = ""
    with pytest.raises(ValueError, match="Missing title for PMID 1"):
        prepare_evaluation_text(rows, **settings)


def test_pearson_validity_distinguishes_undefined_from_defined_zero(tmp_path):
    prediction = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    target = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    score, valid = pearson_correlations_with_validity(prediction, target)
    assert score.tolist() == [0.0, 0.0]
    assert valid.tolist() == [False, True]
    report = tmp_path / "val_per_sample_correlations_last.csv"
    write_per_sample_correlations(
        report, experiment="demo", seed=42, checkpoint="last", checkpoint_file="last.ckpt",
        split="val", text_mode="original", shuffle_seed=42, rows=original_rows()[:2],
        correlations=score.numpy(), validity=valid.numpy(),
    )
    assert [(row["pearson_r"], row["pearson_undefined"]) for row in read_csv(report)] == [
        ("", "true"), ("0.0", "false")
    ]


def save_summary(directory, experiment, split, values, role=None):
    directory.mkdir(parents=True, exist_ok=True)
    suffix = f"_{role}" if role else ""
    path = directory / f"{split}_correlation_summary{suffix}.json"
    path.write_text(
        summarize_correlations(np.asarray(values), experiment_name=experiment, split=split).model_dump_json(),
        encoding="utf-8",
    )
    return path


def test_migrate_archive_and_rebuild_both_summary_levels(tmp_path):
    analysis = tmp_path / "full_demo/seed42/analysis"
    best = save_summary(analysis, "full_demo", "val", [0.25, 0.5])
    last = save_summary(analysis / "last", "full_demo/last", "test", [0.0])
    raw_best, raw_last = best.read_bytes(), last.read_bytes()
    np.save(analysis / "val_correlations.npy", [0.25, 0.5])
    np.save(analysis / "last/test_correlations.npy", [0.0])
    plots = (analysis / "val_correlation_distribution.png", analysis / "last/test_correlation_by_peak_count.png")
    for plot in plots:
        plt.imsave(plot, np.zeros((40, 120, 3)))
    (analysis / "learning_curves.png").write_bytes(b"existing curves")
    other_seed = tmp_path / "full_demo/seed7/analysis"
    save_summary(other_seed, "full_demo", "train", [0.25], "best")
    save_summary(analysis / "diagnostics/title-only", "full_demo", "test", [0.99], "best")

    assert migrate_saved_analysis(tmp_path)
    assert not (analysis / "last").exists()
    assert (analysis / "learning_curves.png").read_bytes() == b"existing curves"
    assert (analysis / "val_correlation_summary_best.json").read_bytes() == raw_best
    assert (analysis / "test_correlation_summary_last.json").read_bytes() == raw_last
    np.testing.assert_array_equal(np.load(analysis / "test_correlations_last.npy"), [0.0])
    assert (analysis / "val_correlation_distribution_best.png").is_file()
    with Image.open(analysis / "test_correlation_by_peak_count_last.png") as image:
        assert "Last" in image.info["Title"]
    summary = rebuild_correlation_summaries(tmp_path)
    global_rows = read_csv(summary)
    assert [row["seed"] for row in global_rows] == ["7", "42"]
    assert global_rows[1]["val_best"] == "0.375"
    assert global_rows[1]["test_last"] == "0.0"
    assert global_rows[1]["test_best"] == ""
    local = read_csv(analysis / "correlation_summary.csv")
    assert len(local) == 6
    assert {(row["split"], row["checkpoint"]) for row in local} == {
        (split, role) for split in ("train", "val", "test") for role in ("best", "last")
    }
    original_summary = summary.read_bytes()
    assert migrate_saved_analysis(tmp_path)
    assert rebuild_correlation_summaries(tmp_path).read_bytes() == original_summary
    save_summary(analysis, "full_demo", "val", [0.1])
    with pytest.raises(ValueError, match="Conflicting correlation summaries"):
        rebuild_correlation_summaries(tmp_path)
    assert summary.read_bytes() == original_summary


def test_best_checkpoint_uses_validation_score_to_break_rounded_ties(tmp_path):
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    better = directory / "best-corr-epoch=2-val_corr=0.1000.ckpt"
    worse = directory / "best-corr-epoch=9-val_corr=0.1000.ckpt"
    better.touch()
    worse.touch()
    with pytest.raises(ValueError, match="Ambiguous best correlation checkpoints"):
        find_best_corr_checkpoint(tmp_path)
    log = tmp_path / "logs/version_0/metrics.csv"
    log.parent.mkdir(parents=True)
    log.write_text("epoch,val/corr\n2,0.10004\n9,0.10001\n", encoding="utf-8")
    assert find_best_corr_checkpoint(tmp_path) == better


def test_cli_keeps_diagnostics_separate_and_exports_actual_text(tmp_path, monkeypatch):
    class Model(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return self.prediction.expand(input_ids.shape[0], -1, -1)

    model = Model()
    model.model = lambda input_ids, attention_mask: model(input_ids, attention_mask)
    model.register_buffer("prediction", torch.tensor([[[0.0, 1.0, 0.0, 1.0]]]))
    model.register_buffer("brain_mask", torch.ones(4))
    monkeypatch.setattr(analyze_experiments, "load_trained_module", lambda *args: model)
    monkeypatch.setattr(analyze_experiments.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(analyze_experiments.torch.backends.mps, "is_available", lambda: False)
    texts_seen = []

    def encode(value, **kwargs):
        texts_seen.append(value)
        return [1, 2]

    tokenizer = SimpleNamespace(encode=encode)
    monkeypatch.setattr(analyze_experiments.BertTokenizer, "from_pretrained", lambda _: tokenizer)
    rows = original_rows()
    for row in rows:
        row["text_sources"] = {"title": row["paper_title"]}
        np.save(tmp_path / row["npy_path"], np.array([0, 0, 1, 1], dtype=np.float32))
    write_jsonl(rows, tmp_path / "blocks.jsonl")
    write_jsonl(rows, tmp_path / "index.jsonl")
    (tmp_path / "experiments.json").write_text('{"demo": {}}', encoding="utf-8")
    output = tmp_path / "outputs/text2brain"
    run = output / "demo/seed7"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints/best-corr-epoch=4-val_corr=0.1.ckpt").touch()
    (run / "train_config.json").write_text(json.dumps({
        "seed": 7,
        "experiment_blocks_path": "blocks.jsonl",
        "activation_index_path": "index.jsonl",
        "activation_maps_root": ".",
        "num_workers": 0,
    }), encoding="utf-8")
    save_summary(output / "another/seed42/analysis", "another", "test", [0.25], "last")
    args = ["--repo-root", str(tmp_path), "--experiments", "experiments.json", "--only", "demo",
            "--seed", "7", "--splits", "val"]
    assert analyze_experiments.main(args) == 0
    analysis = run / "analysis"
    benchmark = (output / "correlation_summary.csv").read_bytes()
    assert [row["experiment_name"] for row in read_csv(output / "correlation_summary.csv")] == ["another", "demo"]
    for mode, folder in [("shuffled", Path("shuffled/seed42")), ("title-only", Path("title-only"))]:
        texts_seen.clear()
        assert analyze_experiments.main([*args, "--text-mode", mode]) == 0
        report = read_csv(analysis / "diagnostics" / folder / "val_per_sample_correlations_best.csv")
        assert [row["text"] for row in report] == texts_seen
        assert [row["block_id"] for row in report] == [row["block_id"] for row in rows]
        assert all(row["pearson_r"] == "0.0" and row["pearson_undefined"] == "false" for row in report)
        if mode == "shuffled":
            assert all(row["pmid"] != row["source_pmid"] for row in report)
    assert (output / "correlation_summary.csv").read_bytes() == benchmark
