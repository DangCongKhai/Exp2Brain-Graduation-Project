"""Repeated paper-split files for v6 cross-validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.inventory import read_jsonl, write_jsonl
from src.pipeline import assign_splits
from src.training.cv_splits import build_split_seeds


def _block(
    pmid: int,
    block_id: str,
    *,
    coordinates: list[list[float]] | None = None,
    text: str | None = None,
) -> dict:
    sentence = text or f"paper {pmid} {block_id}"
    return {
        "pmid": pmid,
        "pmcid": pmid,
        "table_id": "T1",
        "block_id": block_id,
        "coordinates": coordinates or [[float(pmid), 1.0, 2.0]],
        "text": sentence,
        "text_variants": [sentence, f"{sentence} paraphrase"],
        "fallback_text": "",
        "split": "train",
    }


def _canonical_records(n_papers: int = 20) -> list[dict]:
    records = [_block(pmid, "b0") for pmid in range(1, n_papers + 1)]
    assigned, _stats = assign_splits(
        records,
        seed=42,
        test_ratio=0.10,
        val_ratio=0.15,
        keyword_split=False,
    )
    by_identity = {
        (int(row["pmid"]), str(row["table_id"]), str(row["block_id"])): row
        for row in assigned
    }
    canonical = []
    for record in records:
        identity = (int(record["pmid"]), str(record["table_id"]), str(record["block_id"]))
        canonical.append(by_identity[identity])
    return canonical


def _write_dataset(tmp_path: Path, records: list[dict], *, drop_map_for: tuple | None = None) -> Path:
    processed = tmp_path / "data" / "demo" / "processed"
    maps_dir = processed / "activation_maps"
    maps_dir.mkdir(parents=True)
    write_jsonl(records, processed / "experiment_blocks.jsonl")
    (processed / "dataset_summary.json").write_text(
        json.dumps({"n_blocks": len(records)}) + "\n",
        encoding="utf-8",
    )
    index_rows = []
    for record in records:
        identity = (int(record["pmid"]), str(record["table_id"]), str(record["block_id"]))
        if drop_map_for == identity:
            continue
        index_rows.append(
            {
                "pmid": record["pmid"],
                "table_id": record["table_id"],
                "block_id": record["block_id"],
                "npy_path": f"{record['pmid']}/T1__{record['block_id']}.npy",
            }
        )
    write_jsonl(index_rows, maps_dir / "index.jsonl")
    return processed


def _split_by_pmid(records: list[dict]) -> dict[int, str]:
    split_by_pmid: dict[int, str] = {}
    for record in records:
        pmid = int(record["pmid"])
        split = str(record["split"])
        previous = split_by_pmid.get(pmid)
        if previous is not None and previous != split:
            raise AssertionError(f"PMID {pmid} appears in {previous} and {split}")
        split_by_pmid[pmid] = split
    return split_by_pmid


def test_new_split_seed_changes_paper_membership_and_keeps_papers_together(
    tmp_path: Path,
):
    canonical = _canonical_records()
    processed = _write_dataset(tmp_path, canonical)

    build_split_seeds(tmp_path, "demo", [43])

    written = read_jsonl(processed / "splits" / "split_seed_43" / "experiment_blocks.jsonl")
    original_splits = _split_by_pmid(canonical)
    new_splits = _split_by_pmid(written)
    assert set(new_splits) == set(original_splits)
    assert new_splits != original_splits
    assert {record["split"] for record in written} <= {"train", "val", "test"}


def test_shared_coordinate_papers_stay_in_one_split(tmp_path: Path):
    shared = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    records = [_block(1, "shared", coordinates=shared), _block(2, "shared", coordinates=shared)]
    records.extend(_block(pmid, "b0") for pmid in range(3, 21))
    assigned, _stats = assign_splits(
        records, seed=42, test_ratio=0.10, val_ratio=0.15, keyword_split=False
    )
    by_identity = {
        (int(row["pmid"]), str(row["table_id"]), str(row["block_id"])): row
        for row in assigned
    }
    canonical = [
        by_identity[(int(record["pmid"]), str(record["table_id"]), str(record["block_id"]))]
        for record in records
    ]
    processed = _write_dataset(tmp_path, canonical)

    build_split_seeds(tmp_path, "demo", [43])

    written = read_jsonl(processed / "splits" / "split_seed_43" / "experiment_blocks.jsonl")
    splits = _split_by_pmid(written)
    assert splits[1] == splits[2]


def test_non_split_fields_are_unchanged(tmp_path: Path):
    canonical = _canonical_records()
    processed = _write_dataset(tmp_path, canonical)

    build_split_seeds(tmp_path, "demo", [43])

    written = read_jsonl(processed / "splits" / "split_seed_43" / "experiment_blocks.jsonl")
    original_by_identity = {
        (int(row["pmid"]), str(row["table_id"]), str(row["block_id"])): row
        for row in canonical
    }
    assert len(written) == len(canonical)
    for row in written:
        identity = (int(row["pmid"]), str(row["table_id"]), str(row["block_id"]))
        original = original_by_identity[identity]
        for key, value in original.items():
            if key == "split":
                continue
            assert row[key] == value
        assert set(row) == set(original)


def test_seed42_mismatch_raises_and_writes_nothing(tmp_path: Path):
    canonical = _canonical_records()
    canonical[0] = dict(canonical[0])
    canonical[0]["split"] = "test" if canonical[0]["split"] != "test" else "train"
    processed = _write_dataset(tmp_path, canonical)
    original_summary = (processed / "dataset_summary.json").read_text(encoding="utf-8")
    original_blocks = (processed / "experiment_blocks.jsonl").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="seed 42"):
        build_split_seeds(tmp_path, "demo", [43])

    assert not (processed / "splits").exists()
    assert (processed / "dataset_summary.json").read_text(encoding="utf-8") == original_summary
    assert (processed / "experiment_blocks.jsonl").read_text(encoding="utf-8") == original_blocks


def test_unmapped_canonical_blocks_are_kept(tmp_path: Path):
    canonical = _canonical_records()
    missing = (
        int(canonical[0]["pmid"]),
        str(canonical[0]["table_id"]),
        str(canonical[0]["block_id"]),
    )
    processed = _write_dataset(tmp_path, canonical, drop_map_for=missing)

    build_split_seeds(tmp_path, "demo", [43])

    written = read_jsonl(processed / "splits" / "split_seed_43" / "experiment_blocks.jsonl")
    assert len(written) == len(canonical)
    summary = json.loads(
        (processed / "splits" / "split_seed_43" / "split_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["n_blocks_without_maps"] == 1


def test_index_map_without_a_block_raises_and_writes_nothing(tmp_path: Path):
    canonical = _canonical_records()
    processed = _write_dataset(tmp_path, canonical)
    index_path = processed / "activation_maps" / "index.jsonl"
    index_rows = read_jsonl(index_path)
    index_rows.append(
        {
            "pmid": 999999,
            "table_id": "T1",
            "block_id": "ghost",
            "npy_path": "999999/T1__ghost.npy",
        }
    )
    write_jsonl(index_rows, index_path)

    with pytest.raises(ValueError, match="map"):
        build_split_seeds(tmp_path, "demo", [43])

    assert not (processed / "splits" / "split_seed_43" / "experiment_blocks.jsonl").exists()
