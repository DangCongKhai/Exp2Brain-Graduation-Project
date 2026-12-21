#!/usr/bin/env python3
"""Turn experiment blocks into cropped 4 mm MNI activation maps."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_paths import DEFAULT_DATASET_NAME, resolve_dataset_paths
from src.inventory import read_jsonl
from src.maps.activation_volume import write_activation_maps

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rasterize experiment-block peaks into (40, 48, 40) .npy maps."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help="Dataset folder under data/ whose processed outputs are rasterized.",
    )
    parser.add_argument(
        "--experiment-blocks",
        type=Path,
        default=None,
        help="JSONL of experiment blocks (default: the dataset's experiment_blocks.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for maps and index.jsonl (default: the dataset's activation_maps/).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    dataset_paths = resolve_dataset_paths(repo_root, args.dataset)
    experiment_blocks_path = args.experiment_blocks or (
        dataset_paths.processed / "experiment_blocks.jsonl"
    )
    if not experiment_blocks_path.is_absolute():
        experiment_blocks_path = repo_root / experiment_blocks_path
    output_dir = args.output_dir or (dataset_paths.processed / "activation_maps")
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir

    records = read_jsonl(experiment_blocks_path)
    logger.info("Loaded %s experiment blocks from %s", len(records), experiment_blocks_path)
    index_rows = write_activation_maps(records, output_dir)
    logger.info("Wrote %s maps and index to %s", len(index_rows), output_dir)


if __name__ == "__main__":
    main()
