#!/usr/bin/env python3
"""List or delete rewrite-cache files with empty or malformed Call 1 tasks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_paths import DEFAULT_DATASET_NAME, resolve_dataset_paths
from src.text.llm_rewrite import join_rewrite_text


def call1_is_empty_or_malformed(payload: dict[str, Any]) -> bool:
    call1 = payload.get("call1")
    if not isinstance(call1, dict):
        return True
    experiments = call1.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        return True
    for experiment in experiments:
        if not isinstance(experiment, dict):
            continue
        task = join_rewrite_text(experiment.get("task"))
        if task:
            return False
    return True


def sweep_reasons(payload: dict[str, Any]) -> list[str]:
    if call1_is_empty_or_malformed(payload):
        return ["empty_or_malformed_task"]
    return []


def sweep_rewrite_cache(
    cache_dir: Path | str,
    *,
    delete: bool = False,
) -> list[dict[str, Any]]:
    """Scan per-PMID rewrite caches and optionally delete empty-task files.

    Args:
        cache_dir: Directory of ``{pmid}.json`` rewrite caches.
        delete: If True, unlink files that fail the sweep.

    Returns:
        list[dict]: One record per bad file with pmid, path, and reasons.
    """
    directory = Path(cache_dir)
    found: list[dict[str, Any]] = []
    if not directory.exists():
        return found
    for cache_path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            found.append(
                {
                    "pmid": cache_path.stem,
                    "path": str(cache_path),
                    "reasons": ["empty_or_malformed_task"],
                }
            )
            if delete:
                cache_path.unlink(missing_ok=True)
            continue
        if not isinstance(payload, dict):
            reasons = ["empty_or_malformed_task"]
        else:
            reasons = sweep_reasons(payload)
        if not reasons:
            continue
        record = {
            "pmid": payload.get("pmid", cache_path.stem),
            "path": str(cache_path),
            "reasons": reasons,
        }
        found.append(record)
        if delete:
            cache_path.unlink(missing_ok=True)
    return found


def summarize_sweep_records(records: list[dict[str, Any]]) -> dict[str, int]:
    n_empty = 0
    for record in records:
        reasons = set(record.get("reasons") or [])
        if "empty_or_malformed_task" in reasons:
            n_empty += 1
    return {
        "n_bad": len(records),
        "n_empty_or_malformed_task": n_empty,
    }


def build_sweep_report(
    records: list[dict[str, Any]],
    *,
    action: str,
    cache_dir: Path | str,
) -> dict[str, Any]:
    return {
        "action": action,
        "cache_dir": str(cache_dir),
        **summarize_sweep_records(records),
        "files": records,
    }


def write_sweep_report(report: dict[str, Any], report_path: Path | str) -> Path:
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dry-run or delete rewrite caches with an empty or malformed Call 1 task."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME)
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Directory of per-PMID rewrite JSON files.",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete matching files. Default is a dry run.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="JSON path for the detailed file list.",
    )
    args = parser.parse_args()
    processed = resolve_dataset_paths(ROOT, args.dataset).processed
    if args.cache_dir is None:
        args.cache_dir = str(processed / "rewrite_cache")
    if args.report is None:
        args.report = str(processed / "rewrite_cache_sweep.json")
    records = sweep_rewrite_cache(args.cache_dir, delete=args.delete)
    action = "deleted" if args.delete else "would_delete"
    report = build_sweep_report(
        records, action=action, cache_dir=args.cache_dir
    )
    report_path = write_sweep_report(report, args.report)
    print(
        f"{action}: {report['n_bad']} files\n"
        f"empty_or_malformed_task: {report['n_empty_or_malformed_task']}\n"
        f"wrote details → {report_path}"
    )


if __name__ == "__main__":
    main()
