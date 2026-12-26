"""Build extra paper-split copies of an exported experiment-block file."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from src.dataset_paths import resolve_dataset_paths
from src.inventory import read_jsonl, write_jsonl
from src.pipeline import assign_splits

CANONICAL_SPLIT_SEED = 42
DEFAULT_TEST_RATIO = 0.10
DEFAULT_VAL_RATIO = 0.15
SPLIT_NAMES = ("train", "val", "test")


class SplitSeedSummary(BaseModel):
    """Counts and source path for one rewritten paper split."""

    dataset: str
    split_seed: int
    source_jsonl: str
    n_blocks: int
    n_pmids: int
    n_train_blocks: int
    n_val_blocks: int
    n_test_blocks: int
    n_train_pmids: int
    n_val_pmids: int
    n_test_pmids: int
    n_blocks_without_maps: int
    test_ratio: float
    val_ratio: float
    keyword_split: bool = False


def block_identity(record: dict) -> tuple[int, str, str]:
    """Return the map-join key for one experiment block.

    Args:
        record (dict): Experiment-block or activation-map index row.

    Returns:
        tuple[int, str, str]: ``(pmid, table_id, block_id)``.
    """
    return (int(record["pmid"]), str(record["table_id"]), str(record["block_id"]))


def split_labels_by_identity(records: list[dict]) -> dict[tuple[int, str, str], str]:
    """Map each block identity to its split label.

    Args:
        records (list[dict]): Experiment-block records that already have ``split``.

    Returns:
        dict[tuple[int, str, str], str]: Split name for each block.

    Raises:
        ValueError: A block identity is repeated.
    """
    labels: dict[tuple[int, str, str], str] = {}
    for record in records:
        identity = block_identity(record)
        if identity in labels:
            raise ValueError(f"Duplicate experiment block {identity}.")
        labels[identity] = str(record.get("split") or "")
    return labels


def reassign_block_splits(
    records: list[dict],
    *,
    seed: int,
    test_ratio: float = DEFAULT_TEST_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> tuple[list[dict], dict]:
    """Copy records and replace only the ``split`` field.

    The returned rows keep the input order. Papers stay in one split, and
    papers that share a coordinate set stay together, because assignment
    reuses ``assign_splits``.

    Args:
        records (list[dict]): Canonical exported experiment blocks.
        seed (int): Split seed passed to ``assign_splits``.
        test_ratio (float): Target test share of blocks.
        val_ratio (float): Target validation share of leftover blocks.

    Returns:
        tuple[list[dict], dict]: Relabeled records and the assign-splits stats.
    """
    assigned, stats = assign_splits(
        records,
        seed=seed,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        keyword_split=False,
    )
    assigned_labels = split_labels_by_identity(assigned)
    if len(assigned_labels) != len(records):
        raise ValueError(
            "Split assignment dropped blocks; keyword hold-out must stay off."
        )
    rewritten: list[dict] = []
    for record in records:
        identity = block_identity(record)
        if identity not in assigned_labels:
            raise ValueError(f"Split assignment lost block {identity}.")
        copied = dict(record)
        copied["split"] = assigned_labels[identity]
        rewritten.append(copied)
    return rewritten, stats


def assert_canonical_split_matches_seed42(
    records: list[dict],
    *,
    test_ratio: float = DEFAULT_TEST_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> None:
    """Require the canonical file to be the seed-42 paper split.

    Args:
        records (list[dict]): Current exported experiment blocks.
        test_ratio (float): Target test share used by the original export.
        val_ratio (float): Target validation share used by the original export.

    Raises:
        ValueError: Reassigning with seed 42 does not reproduce the labels.
    """
    rebuilt, _stats = reassign_block_splits(
        records,
        seed=CANONICAL_SPLIT_SEED,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
    )
    if split_labels_by_identity(records) != split_labels_by_identity(rebuilt):
        raise ValueError(
            "Canonical experiment_blocks.jsonl does not match a seed 42 "
            "reassignment. Refusing to write new split files."
        )


def count_blocks_without_maps(records: list[dict], index_rows: list[dict]) -> int:
    """Count experiment blocks that have no shared activation map."""
    map_keys = {block_identity(row) for row in index_rows}
    return sum(1 for record in records if block_identity(record) not in map_keys)


def assert_index_maps_join_to_blocks(records: list[dict], index_rows: list[dict]) -> None:
    """Require every shared activation map to join to an experiment block.

    Training already skips blocks that have no map. A map with no block would
    mean the rewritten split file lost an identity the maps still use.

    Args:
        records (list[dict]): Experiment-block records.
        index_rows (list[dict]): Shared activation-map index rows.

    Raises:
        ValueError: At least one map has no matching block.
    """
    block_keys = {block_identity(record) for record in records}
    missing = [
        block_identity(row)
        for row in index_rows
        if block_identity(row) not in block_keys
    ]
    if missing:
        preview = ", ".join(str(identity) for identity in missing[:5])
        raise ValueError(
            f"{len(missing)} activation maps have no experiment block: {preview}"
        )


def split_seed_dir(processed: Path, split_seed: int) -> Path:
    """Directory that holds one rewritten split file."""
    return processed / "splits" / f"split_seed_{split_seed}"


def summarize_split_records(
    records: list[dict],
    *,
    dataset: str,
    split_seed: int,
    source_jsonl: Path,
    test_ratio: float,
    val_ratio: float,
    n_blocks_without_maps: int,
) -> SplitSeedSummary:
    """Count blocks and papers in each split."""
    block_counts = {name: 0 for name in SPLIT_NAMES}
    pmids_by_split = {name: set() for name in SPLIT_NAMES}
    for record in records:
        split = str(record.get("split") or "")
        if split not in block_counts:
            raise ValueError(f"Unknown split label {split!r}.")
        block_counts[split] += 1
        pmids_by_split[split].add(int(record["pmid"]))
    return SplitSeedSummary(
        dataset=dataset,
        split_seed=split_seed,
        source_jsonl=str(source_jsonl),
        n_blocks=len(records),
        n_pmids=len({int(record["pmid"]) for record in records}),
        n_train_blocks=block_counts["train"],
        n_val_blocks=block_counts["val"],
        n_test_blocks=block_counts["test"],
        n_train_pmids=len(pmids_by_split["train"]),
        n_val_pmids=len(pmids_by_split["val"]),
        n_test_pmids=len(pmids_by_split["test"]),
        n_blocks_without_maps=n_blocks_without_maps,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        keyword_split=False,
    )


def build_split_seeds(
    repo_root: Path | str,
    dataset: str,
    split_seeds: list[int],
    *,
    test_ratio: float = DEFAULT_TEST_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> list[SplitSeedSummary]:
    """Write one experiment-block JSONL per requested split seed.

    The canonical JSONL, activation maps, and dataset summary stay unchanged.
    Seed 42 is checked in memory before any split file is written.

    Args:
        repo_root (Path | str): Repository root.
        dataset (str): Dataset folder under ``data/``.
        split_seeds (list[int]): Split seeds to write.
        test_ratio (float): Target test share of blocks.
        val_ratio (float): Target validation share of leftover blocks.

    Returns:
        list[SplitSeedSummary]: One summary per written split seed.
    """
    if not split_seeds:
        raise ValueError("At least one split seed is required.")
    repo_root = Path(repo_root)
    dataset_paths = resolve_dataset_paths(repo_root, dataset)
    canonical_path = dataset_paths.processed / "experiment_blocks.jsonl"
    index_path = dataset_paths.processed / "activation_maps" / "index.jsonl"
    records = read_jsonl(canonical_path)
    if not records:
        raise ValueError(f"No experiment blocks in {canonical_path}.")
    index_rows = read_jsonl(index_path)
    if not index_rows:
        raise ValueError(f"No activation-map index in {index_path}.")

    assert_canonical_split_matches_seed42(
        records, test_ratio=test_ratio, val_ratio=val_ratio
    )
    assert_index_maps_join_to_blocks(records, index_rows)
    n_blocks_without_maps = count_blocks_without_maps(records, index_rows)

    pending: list[tuple[int, list[dict], SplitSeedSummary]] = []
    for split_seed in split_seeds:
        rewritten, _stats = reassign_block_splits(
            records,
            seed=split_seed,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
        )
        rewritten_ids = set(split_labels_by_identity(rewritten))
        canonical_ids = set(split_labels_by_identity(records))
        if rewritten_ids != canonical_ids:
            raise ValueError("Rewritten split file changed the block identities.")
        assert_index_maps_join_to_blocks(rewritten, index_rows)
        summary = summarize_split_records(
            rewritten,
            dataset=dataset,
            split_seed=split_seed,
            source_jsonl=canonical_path,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            n_blocks_without_maps=n_blocks_without_maps,
        )
        pending.append((split_seed, rewritten, summary))

    summaries: list[SplitSeedSummary] = []
    for split_seed, rewritten, summary in pending:
        output_dir = split_seed_dir(dataset_paths.processed, split_seed)
        write_jsonl(rewritten, output_dir / "experiment_blocks.jsonl")
        summary_path = output_dir / "split_summary.json"
        summary_path.write_text(
            summary.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        summaries.append(summary)
    return summaries


def parse_split_seeds(seeds_text: str) -> list[int]:
    """Parse a comma-separated split-seed list.

    Args:
        seeds_text (str): Text such as ``43,44,45,46``.

    Returns:
        list[int]: Split seeds in the given order.
    """
    seeds = [int(part.strip()) for part in seeds_text.split(",") if part.strip()]
    if not seeds:
        raise ValueError("Need at least one split seed.")
    return seeds
