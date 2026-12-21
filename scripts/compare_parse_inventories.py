#!/usr/bin/env python3
"""Compare baseline vs current parse inventories → parse_diff.json.

Typical stash workflow (latest parse logic still uncommitted):

  # 1. Stash new parse + this script together
  git stash push -u -m "new-parse-and-regression"

  # 2. Old code: run parse and snapshot inventory as baseline
  python scripts/run_pipeline.py --step parse \\
    --snapshot-inventory data/processed/baselines/table_inventory_before.jsonl

  # 3. Restore new code
  git stash pop

  # 4. New code: run parse (writes table_inventory.jsonl)
  python scripts/run_pipeline.py --step parse

  # 5. Diff
  python scripts/compare_parse_inventories.py \\
    --baseline data/processed/baselines/table_inventory_before.jsonl \\
    --current data/processed/table_inventory.jsonl \\
    --out data/processed/parse_diff.json

Or after step 4, pass --compare-baseline to run_pipeline.py to do step 5 automatically.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_paths import DEFAULT_DATASET_NAME, resolve_dataset_paths
from src.tables.regression import compare_parse_inventories, write_parse_diff


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="table_inventory.jsonl from the older parse run",
    )
    p.add_argument("--dataset", default=DEFAULT_DATASET_NAME)
    p.add_argument(
        "--current",
        type=Path,
        default=None,
        help="table_inventory.jsonl from the newer parse run",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Where to write the before/after report",
    )
    p.add_argument("--baseline-label", default="before")
    p.add_argument("--current-label", default="after")
    args = p.parse_args()
    processed = resolve_dataset_paths(ROOT, args.dataset).processed
    if args.current is None:
        args.current = processed / "table_inventory.jsonl"
    if args.out is None:
        args.out = processed / "parse_diff.json"

    if not args.baseline.exists():
        raise SystemExit(f"Baseline not found: {args.baseline}")
    if not args.current.exists():
        raise SystemExit(f"Current inventory not found: {args.current}")

    report = compare_parse_inventories(
        args.baseline,
        args.current,
        baseline_label=args.baseline_label,
        current_label=args.current_label,
    )
    write_parse_diff(report, args.out)
    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
