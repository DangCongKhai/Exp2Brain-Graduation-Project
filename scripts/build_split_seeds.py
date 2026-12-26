#!/usr/bin/env python3
"""Write extra paper-split copies of a dataset's experiment_blocks.jsonl."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.cv_splits import (
    DEFAULT_TEST_RATIO,
    DEFAULT_VAL_RATIO,
    build_split_seeds,
    parse_split_seeds,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reassign train/val/test papers with new split seeds and write "
            "one experiment_blocks.jsonl per seed. Maps stay shared."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--dataset",
        default="v6_more_papers",
        help="Dataset folder under data/ whose canonical export is resplit.",
    )
    parser.add_argument(
        "--split-seeds",
        default="43,44,45,46",
        help="Comma-separated split seeds. Default: 43,44,45,46.",
    )
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    split_seeds = parse_split_seeds(args.split_seeds)
    summaries = build_split_seeds(
        args.repo_root.resolve(),
        args.dataset,
        split_seeds,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
    )
    payload = [summary.model_dump() for summary in summaries]
    print(json.dumps(payload, indent=2))
    logger.info("Wrote %s split file(s) for dataset %s", len(summaries), args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
