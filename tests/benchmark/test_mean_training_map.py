import json

from src.benchmark.predictors import training_map_paths


def test_mean_selection_follows_the_run_split_and_filters_overrides(tmp_path):
    maps = tmp_path / "maps"
    maps.mkdir()
    index = []
    blocks = []
    for paper, original_split, run_split in [
        (1, "train", "test"), (2, "val", "train"), (3, "test", "val"),
    ]:
        key = {"pmid": paper, "table_id": "t1", "block_id": "default"}
        blocks.append({**key, "split": run_split, "text": "A contrast"})
        name = f"{paper}.npy"
        (maps / name).touch()
        index.append({**key, "npy_path": name, "split": original_split})
    stale = maps / "old.npy"
    stale.touch()
    for filename, rows in (("index.jsonl", index), ("blocks.jsonl", blocks)):
        (tmp_path / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "train_config.json").write_text(json.dumps({
        "experiment_blocks_path": "blocks.jsonl",
        "activation_index_path": "index.jsonl",
        "activation_maps_root": "maps",
    }))

    expected = [maps / "2.npy"]
    assert training_map_paths(tmp_path, tmp_path) == expected
    assert training_map_paths(tmp_path, tmp_path, "maps/*.npy") == expected
