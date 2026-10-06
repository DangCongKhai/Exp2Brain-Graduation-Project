"""Experiment registry, upload staging, and instance teardown helpers."""

from pathlib import Path

from src.training.config import load_train_config
from src.training.experiments import (
    UPLOAD_IGNORE_PATTERNS,
    build_experiment_config,
    delete_checkpoints,
    destroy_this_instance,
    load_experiment_registry,
    select_experiment_names,
    upload_run_dir,
)


def test_experiment_registry_has_eight_named_overlays():
    registry = load_experiment_registry(
        Path(__file__).resolve().parents[1] / "configs/experiments_text2brain.json"
    )
    assert len(registry) == 8
    assert "none_brain_masked_mse" in registry
    assert "sigmoid_brain_masked_mse" in registry
    assert "hardtanh01_brain_masked_mse" not in registry
    names = select_experiment_names(registry, "none_mse,sigmoid_mse")
    assert names == ["none_mse", "sigmoid_mse"]
    try:
        select_experiment_names(registry, "not_a_real_experiment")
    except ValueError as error:
        assert "not_a_real_experiment" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_build_experiment_config_merges_base_and_overlay():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(repo_root / "configs/experiments_text2brain.json")
    config = build_experiment_config(base, registry, "sigmoid_peak_weighted_mse")
    assert config.experiment_name == "sigmoid_peak_weighted_mse"
    assert config.output_activation == "sigmoid"
    assert config.loss_name == "peak_weighted_mse"
    assert config.batch_size == base.batch_size


def test_upload_run_dir_skips_last_checkpoint_and_delete_keeps_logs(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    checkpoints = run_dir / "checkpoints"
    logs = run_dir / "logs" / "version_0"
    checkpoints.mkdir(parents=True)
    logs.mkdir(parents=True)
    (run_dir / "train_config.json").write_text("{}", encoding="utf-8")
    (checkpoints / "best-mse.ckpt").write_bytes(b"mse")
    (checkpoints / "last.ckpt").write_bytes(b"last")
    (logs / "metrics.csv").write_text("epoch,val/loss\n", encoding="utf-8")

    captured: dict[str, object] = {}

    class FakeApi:
        def upload_folder(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("huggingface_hub.HfApi", lambda: FakeApi())
    upload_run_dir(run_dir, "user/repo", "none_mse/seed42")
    assert captured["folder_path"] == str(run_dir)
    assert captured["ignore_patterns"] == UPLOAD_IGNORE_PATTERNS
    assert "**/last.ckpt" in captured["ignore_patterns"]

    delete_checkpoints(run_dir)
    assert not checkpoints.exists()
    assert (run_dir / "train_config.json").exists()
    assert (run_dir / "logs").exists()


def test_destroy_this_instance_skips_when_upload_failed_or_keep_alive(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(command, check=False):
        calls.append(command)

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("src.training.experiments.subprocess.run", fake_run)
    monkeypatch.setenv("RUNPOD_POD_ID", "pod-1")
    destroy_this_instance(uploads_ok=False)
    destroy_this_instance(uploads_ok=True, keep_alive=True)
    assert calls == []
    destroy_this_instance(uploads_ok=True)
    assert calls == [["runpodctl", "pod", "delete", "pod-1"]]


def test_destroy_vast_uses_container_id(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(command, check=False):
        calls.append(command)

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("src.training.experiments.subprocess.run", fake_run)
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.setenv("CONTAINER_ID", "12345")
    destroy_this_instance(uploads_ok=True)
    assert calls == [["vastai", "destroy", "instance", "12345"]]
