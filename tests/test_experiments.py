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
    start_background_upload,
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


def test_v3_frozen_encoder_runs_train_the_decoder_on_paraphrases():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_v3_text2brain.json"
    )
    expected_losses = {
        "v3_frozen_encoder_brain_masked_mse_paraphrase": "brain_masked_mse",
        "v3_frozen_encoder_brain_masked_peak_weighted_mse_paraphrase": (
            "brain_masked_peak_weighted_mse"
        ),
        "v3_frozen_encoder_brain_masked_peak_weighted_mse_corr_paraphrase": (
            "brain_masked_peak_weighted_mse_corr"
        ),
    }
    assert set(expected_losses) <= set(registry)
    for experiment_name, loss_name in expected_losses.items():
        config = build_experiment_config(base, registry, experiment_name)
        assert config.experiment_name == experiment_name
        assert config.loss_name == loss_name
        assert config.freeze_encoder is True
        assert config.unfreeze_encoder_last_n_layers is None
        assert config.use_text_variants is True
        assert config.shuffle_train_text is False
        assert config.input_text_mode == "original"
        assert config.output_activation == "none"
        assert config.output_batchnorm is True
        assert config.early_stopping_patience == 150
        assert config.experiment_blocks_path == base.experiment_blocks_path
        assert config.activation_maps_root == base.activation_maps_root
    peak_weighted = build_experiment_config(
        base,
        registry,
        "v3_frozen_encoder_brain_masked_peak_weighted_mse_paraphrase",
    )
    hybrid = build_experiment_config(
        base,
        registry,
        "v3_frozen_encoder_brain_masked_peak_weighted_mse_corr_paraphrase",
    )
    assert peak_weighted.peak_weight == 10.0
    assert hybrid.peak_weight == 10.0
    assert hybrid.corr_weight == 0.01


def test_v3_encoder_runs_change_only_what_the_encoder_trains():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_v3_text2brain.json"
    )
    frozen = build_experiment_config(
        base,
        registry,
        "v3_frozen_encoder_brain_masked_peak_weighted_mse_corr_paraphrase",
    )
    last_block = build_experiment_config(
        base,
        registry,
        "v3_unfreeze_encoder_last1_brain_masked_peak_weighted_mse_corr_paraphrase",
    )
    full_encoder = build_experiment_config(
        base,
        registry,
        "v3_full_encoder_brain_masked_peak_weighted_mse_corr_paraphrase",
    )
    assert last_block.freeze_encoder is False
    assert last_block.unfreeze_encoder_last_n_layers == 1
    assert last_block.encoder_pooling == "pooler"
    assert full_encoder.freeze_encoder is False
    assert full_encoder.unfreeze_encoder_last_n_layers is None
    assert full_encoder.encoder_pooling == "pooler"
    ignored = {
        "experiment_name",
        "freeze_encoder",
        "unfreeze_encoder_last_n_layers",
        "encoder_pooling",
    }
    frozen_settings = frozen.model_dump(exclude=ignored)
    assert frozen.weight_decay == 1e-6
    assert last_block.weight_decay == 1e-3
    assert full_encoder.weight_decay == 1e-3
    assert last_block.model_dump(exclude=ignored | {"weight_decay"}) == (
        frozen.model_dump(exclude=ignored | {"weight_decay"})
    )
    assert full_encoder.model_dump(exclude=ignored | {"weight_decay"}) == (
        frozen.model_dump(exclude=ignored | {"weight_decay"})
    )
    slower_encoder = build_experiment_config(
        base,
        registry,
        "v3_unfreeze_encoder_last1_brain_masked_peak_weighted_mse_corr_paraphrase"
        "_encoder_lr_5e_6_patience_50",
    )
    assert slower_encoder.encoder_learning_rate == 5e-6
    assert slower_encoder.early_stopping_patience == 50
    tuned_fields = {"encoder_learning_rate", "early_stopping_patience"}
    assert slower_encoder.model_dump(exclude={"experiment_name"} | tuned_fields) == (
        last_block.model_dump(exclude={"experiment_name"} | tuned_fields)
    )
    masked_words = build_experiment_config(
        base,
        registry,
        "v3_unfreeze_encoder_last1_brain_masked_peak_weighted_mse_corr_paraphrase"
        "_encoder_lr_1e_5_patience_50_whole_word_mask_0_1",
    )
    assert masked_words.encoder_learning_rate == 1e-5
    assert masked_words.early_stopping_patience == 50
    assert masked_words.whole_word_mask_probability == 0.1
    mask_fields = {
        "experiment_name",
        "early_stopping_patience",
        "whole_word_mask_probability",
    }
    assert masked_words.model_dump(exclude=mask_fields) == last_block.model_dump(
        exclude=mask_fields
    )


def test_v4_short_query_run_copies_the_v3_full_encoder_with_patience_50():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    v3_registry = load_experiment_registry(
        repo_root / "configs/experiments_v3_text2brain.json"
    )
    v4_registry = load_experiment_registry(
        repo_root / "configs/experiments_v4_text2brain.json"
    )
    assert not any(name.startswith("v4_") for name in v3_registry)
    full_encoder = build_experiment_config(
        base,
        v3_registry,
        "v3_full_encoder_brain_masked_peak_weighted_mse_corr_paraphrase",
    )
    short_query = build_experiment_config(
        base,
        v4_registry,
        "v4_full_encoder_brain_masked_peak_weighted_mse_corr_short_query_paraphrase",
    )
    assert short_query.early_stopping_patience == 50
    assert short_query.use_text_variants is True
    assert short_query.encoder_learning_rate == 1e-5
    patience_fields = {"experiment_name", "early_stopping_patience"}
    assert short_query.model_dump(exclude=patience_fields) == full_encoder.model_dump(
        exclude=patience_fields
    )


def test_v6_relaxed_experiment_copies_v5_settings_onto_the_new_dataset():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    v5_registry = load_experiment_registry(
        repo_root / "configs/experiments_v5_text2brain.json"
    )
    v6_registry = load_experiment_registry(
        repo_root / "configs/experiments_v6_text2brain.json"
    )
    ignored = {
        "experiment_name",
        "dataset",
        "experiment_blocks_path",
        "activation_index_path",
        "activation_maps_root",
        "brain_mask_path",
    }
    assert set(v6_registry) == {
        "v6_relaxed_more_papers",
        "v6_relaxed_more_papers_shuffle_train_text",
        "v6_relaxed_more_papers_no_text_variants",
        "v6_relaxed_more_papers_split43",
        "v6_relaxed_more_papers_split44",
        "v6_relaxed_more_papers_split45",
        "v6_relaxed_more_papers_split46",
        "v6_frozen_encoder_brain_masked_mse_paraphrase",
        "v6_frozen_encoder_brain_masked_peak_weighted_mse_paraphrase",
        "v6_frozen_encoder_brain_masked_peak_weighted_mse_corr_paraphrase",
    }
    v6_config = build_experiment_config(base, v6_registry, "v6_relaxed_more_papers")
    v5_config = build_experiment_config(
        base, v5_registry, "v5_relaxed_short_query_tags"
    )
    assert v6_config.dataset == "v6_more_papers"
    assert v6_config.experiment_blocks_path == (
        "data/v6_more_papers/processed/experiment_blocks.jsonl"
    )
    assert v6_config.brain_mask_path == (
        "data/v6_more_papers/processed/activation_maps/brain_mask.npy"
    )
    assert v6_config.model_dump(exclude=ignored) == v5_config.model_dump(
        exclude=ignored
    )


def test_v6_ablation_runs_change_only_the_named_training_text_setting():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_v6_text2brain.json"
    )
    baseline = build_experiment_config(base, registry, "v6_relaxed_more_papers")
    shuffled = build_experiment_config(
        base, registry, "v6_relaxed_more_papers_shuffle_train_text"
    )
    no_variants = build_experiment_config(
        base, registry, "v6_relaxed_more_papers_no_text_variants"
    )
    assert shuffled.shuffle_train_text is True
    assert shuffled.use_text_variants is True
    assert no_variants.use_text_variants is False
    assert no_variants.shuffle_train_text is False
    assert shuffled.model_dump(exclude={"experiment_name", "shuffle_train_text"}) == (
        baseline.model_dump(exclude={"experiment_name", "shuffle_train_text"})
    )
    assert no_variants.model_dump(exclude={"experiment_name", "use_text_variants"}) == (
        baseline.model_dump(exclude={"experiment_name", "use_text_variants"})
    )


def test_v6_split_runs_only_change_the_experiment_blocks_path():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_v6_text2brain.json"
    )
    baseline = build_experiment_config(base, registry, "v6_relaxed_more_papers")
    shared_map_paths = {
        "activation_index_path": (
            "data/v6_more_papers/processed/activation_maps/index.jsonl"
        ),
        "activation_maps_root": "data/v6_more_papers/processed/activation_maps",
        "brain_mask_path": (
            "data/v6_more_papers/processed/activation_maps/brain_mask.npy"
        ),
    }
    for split_seed in (43, 44, 45, 46):
        experiment_name = f"v6_relaxed_more_papers_split{split_seed}"
        split_config = build_experiment_config(base, registry, experiment_name)
        assert split_config.dataset == "v6_more_papers"
        assert split_config.experiment_blocks_path == (
            "data/v6_more_papers/processed/splits/"
            f"split_seed_{split_seed}/experiment_blocks.jsonl"
        )
        assert split_config.activation_index_path == shared_map_paths[
            "activation_index_path"
        ]
        assert split_config.activation_maps_root == shared_map_paths[
            "activation_maps_root"
        ]
        assert split_config.brain_mask_path == shared_map_paths["brain_mask_path"]
        assert split_config.model_dump(
            exclude={"experiment_name", "experiment_blocks_path"}
        ) == baseline.model_dump(exclude={"experiment_name", "experiment_blocks_path"})


def test_v6_loss_comparison_copies_the_v3_frozen_encoder_runs():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    v3_registry = load_experiment_registry(
        repo_root / "configs/experiments_v3_text2brain.json"
    )
    v6_registry = load_experiment_registry(
        repo_root / "configs/experiments_v6_text2brain.json"
    )
    baseline = build_experiment_config(base, v6_registry, "v6_relaxed_more_papers")
    ignored = {
        "experiment_name",
        "dataset",
        "experiment_blocks_path",
        "activation_index_path",
        "activation_maps_root",
        "brain_mask_path",
        "text_variant_checks",
        "early_stopping_patience",
    }
    for loss_name in (
        "brain_masked_mse",
        "brain_masked_peak_weighted_mse",
        "brain_masked_peak_weighted_mse_corr",
    ):
        suffix = f"frozen_encoder_{loss_name}_paraphrase"
        v3_config = build_experiment_config(base, v3_registry, f"v3_{suffix}")
        v6_config = build_experiment_config(base, v6_registry, f"v6_{suffix}")
        assert v6_config.loss_name == loss_name
        assert v6_config.freeze_encoder is True
        assert v6_config.early_stopping_patience == 50
        assert v6_config.dataset == "v6_more_papers"
        assert v6_config.experiment_blocks_path == baseline.experiment_blocks_path
        assert v6_config.text_variant_checks == baseline.text_variant_checks
        assert v6_config.model_dump(exclude=ignored) == v3_config.model_dump(
            exclude=ignored
        )


def test_v5_corr_weight_runs_copy_the_relaxed_baseline():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_v5_text2brain.json"
    )
    relaxed = build_experiment_config(base, registry, "v5_relaxed_short_query_tags")
    expected_weights = {
        "v5_relaxed_short_query_tags_corr_0_05": 0.05,
        "v5_relaxed_short_query_tags_corr_0_1": 0.1,
    }
    ignored = {"experiment_name", "corr_weight"}
    for experiment_name, corr_weight in expected_weights.items():
        config = build_experiment_config(base, registry, experiment_name)
        assert config.corr_weight == corr_weight
        assert config.peak_weight == 10.0
        assert config.freeze_encoder is False
        assert config.unfreeze_encoder_last_n_layers is None
        assert config.model_dump(exclude=ignored) == relaxed.model_dump(exclude=ignored)


def test_build_experiment_config_merges_base_and_overlay():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(repo_root / "configs/experiments_text2brain.json")
    config = build_experiment_config(base, registry, "sigmoid_peak_weighted_mse")
    assert config.experiment_name == "sigmoid_peak_weighted_mse"
    assert config.output_activation == "sigmoid"
    assert config.loss_name == "peak_weighted_mse"
    assert config.freeze_encoder is False
    assert config.batch_size == base.batch_size


def test_full_frozen_paraphrase_run_keeps_the_paraphrase_settings():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_full_text2brain.json"
    )
    paraphrase = build_experiment_config(
        base, registry, "full_none_peak_weighted_mse_corr_paraphrase_v1"
    )
    frozen = build_experiment_config(
        base,
        registry,
        "full_none_frozen_brain_masked_peak_weighted_mse_corr_paraphrase_v1",
    )
    assert frozen.output_activation == "none"
    assert frozen.output_batchnorm is True
    assert frozen.loss_name == "brain_masked_peak_weighted_mse_corr"
    assert frozen.peak_weight == 10.0
    assert frozen.corr_weight == 0.01
    assert frozen.train_subset_size is None
    assert frozen.input_text_mode == "original"
    assert frozen.use_text_variants is True
    assert frozen.early_stopping_patience == 150
    assert frozen.freeze_encoder is True
    assert paraphrase.use_text_variants is True
    assert paraphrase.early_stopping_patience == frozen.early_stopping_patience
    assert paraphrase.output_batchnorm is frozen.output_batchnorm


def test_full_unfreeze_overlays_select_pooling_and_top_blocks():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_full_text2brain.json"
    )
    pooler = build_experiment_config(
        base,
        registry,
        "full_none_unfreeze2_pooler_brain_masked_peak_weighted_mse_corr_paraphrase_v1",
    )
    mean = build_experiment_config(
        base,
        registry,
        "full_none_unfreeze2_mean_brain_masked_peak_weighted_mse_corr_paraphrase_v1",
    )
    for config in (pooler, mean):
        assert config.output_activation == "none"
        assert config.output_batchnorm is True
        assert config.loss_name == "brain_masked_peak_weighted_mse_corr"
        assert config.peak_weight == 10.0
        assert config.corr_weight == 0.01
        assert config.train_subset_size is None
        assert config.input_text_mode == "original"
        assert config.use_text_variants is True
        assert config.early_stopping_patience == 150
        assert config.unfreeze_encoder_last_n_layers == 2
        assert config.freeze_encoder is False
    assert pooler.encoder_pooling == "pooler"
    assert mean.encoder_pooling == "mean"


def test_regularization_overlays_share_dropout_and_weight_decay():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_full_text2brain.json"
    )
    control = build_experiment_config(
        base, registry, "full_none_peak_weighted_mse_corr_paraphrase_v1"
    )
    unfreeze2 = build_experiment_config(
        base,
        registry,
        "full_none_peak_weighted_mse_corr_paraphrase_v1_unfreeze2_dropout_0_7_weight_decay_0_01",
    )
    unfreeze1 = build_experiment_config(
        base,
        registry,
        "full_none_peak_weighted_mse_corr_paraphrase_v1_unfreeze1_dropout_0_7_weight_decay_0_01",
    )
    for config in (unfreeze2, unfreeze1):
        assert config.loss_name == control.loss_name
        assert config.use_text_variants is True
        assert config.peak_weight == control.peak_weight
        assert config.corr_weight == control.corr_weight
        assert config.early_stopping_patience == control.early_stopping_patience
        assert config.output_batchnorm is True
        assert config.dropout == 0.7
        assert config.weight_decay == 0.01
    assert unfreeze2.unfreeze_encoder_last_n_layers == 2
    assert unfreeze1.unfreeze_encoder_last_n_layers == 1


def test_overfit_registry_uses_constant_lr_and_no_early_stopping():
    repo_root = Path(__file__).resolve().parents[1]
    base = load_train_config(repo_root / "configs/train_text2brain.json")
    registry = load_experiment_registry(
        repo_root / "configs/experiments_overfit_text2brain.json"
    )
    assert list(registry) == [
        "overfit_subset128_mse",
        "overfit_subset256_mse",
        "overfit_subset512_mse",
        "overfit_subset128_mse_no_output_bn",
        "overfit_subset512_mse_no_output_bn",
    ]
    assert base.output_batchnorm is True
    subset = build_experiment_config(base, registry, "overfit_subset128_mse")
    assert subset.output_activation == "none"
    assert subset.loss_name == "mse"
    assert subset.dropout == 0
    assert subset.weight_decay == 0
    assert subset.disable_early_stopping is True
    assert subset.lr_schedule == "constant"
    assert subset.train_subset_size == 128
    assert subset.encoder_learning_rate == 1e-5
    assert subset.decoder_learning_rate == 1e-2
    assert subset.epochs == base.epochs
    middle = build_experiment_config(base, registry, "overfit_subset256_mse")
    largest = build_experiment_config(base, registry, "overfit_subset512_mse")
    assert middle.train_subset_size == 256
    assert largest.train_subset_size == 512
    assert middle.loss_name == "mse"
    assert largest.decoder_learning_rate == subset.decoder_learning_rate
    assert base.decoder_learning_rate == 3e-2
    assert subset.output_batchnorm is True
    assert middle.output_batchnorm is True
    assert largest.output_batchnorm is True
    no_bn = build_experiment_config(base, registry, "overfit_subset128_mse_no_output_bn")
    assert no_bn.output_batchnorm is False
    expected = subset.model_dump(exclude={"experiment_name", "output_batchnorm"})
    assert no_bn.model_dump(exclude={"experiment_name", "output_batchnorm"}) == expected


def test_upload_run_dir_keeps_last_checkpoint_and_delete_keeps_logs(tmp_path, monkeypatch):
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
    assert "**/last.ckpt" not in captured["ignore_patterns"]

    delete_checkpoints(run_dir)
    assert not checkpoints.exists()
    assert (run_dir / "train_config.json").exists()
    assert (run_dir / "logs").exists()


def test_start_background_upload_includes_last_checkpoint(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_popen(command, cwd=None):
        captured["command"] = command
        captured["cwd"] = cwd

        class Process:
            pid = 7

        return Process()

    monkeypatch.setattr("src.training.experiments.subprocess.Popen", fake_popen)
    start_background_upload(
        tmp_path,
        "user/repo",
        "overfit_subset128_mse/seed42",
    )
    script = captured["command"][2]
    assert "ignore_patterns" not in script
    assert "last.ckpt" not in script


def test_run_experiment_analysis_requests_last_checkpoint(monkeypatch, tmp_path):
    from scripts.run_experiments import run_experiment_analysis

    captured: dict[str, object] = {}

    def fake_run(command, check=False):
        captured["command"] = command

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr("scripts.run_experiments.subprocess.run", fake_run)
    exit_code = run_experiment_analysis(
        tmp_path, tmp_path / "experiments.json", "overfit_subset128_mse", 42
    )
    assert exit_code == 0
    command = list(captured["command"])
    assert command[command.index("--checkpoints") + 1] == "best-corr,last"
    assert command[command.index("--splits") + 1] == "train,val,test"
    assert command[command.index("--only") + 1] == "overfit_subset128_mse"
    assert command[command.index("--seed") + 1] == "42"


def test_write_train_time_records_elapsed_seconds(tmp_path):
    import json

    from scripts.run_experiments import format_training_duration, write_train_time

    assert format_training_duration(3661) == "1h 1m 1s"
    path = write_train_time(tmp_path, "overfit_subset128_mse", 0, 3661.4)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["experiment_name"] == "overfit_subset128_mse"
    assert payload["exit_code"] == 0
    assert payload["elapsed_seconds"] == 3661.4
    assert payload["elapsed"] == "1h 1m 1s"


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
    assert calls == [["runpodctl", "remove", "pod", "pod-1"]]
    calls.clear()
    destroy_this_instance(uploads_ok=True, analysis_ok=False)
    assert calls == []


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
