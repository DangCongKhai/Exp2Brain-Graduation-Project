#!/usr/bin/env python3
"""List or delete rewrite-cache files with empty/malformed Call 1 or region leakage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.text.llm_rewrite import has_region_leakage, load_anatomy_lexicon, join_rewrite_text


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


def collected_block_texts(payload: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    call2 = payload.get("call2")
    if isinstance(call2, dict):
        for table_data in call2.values():
            if not isinstance(table_data, dict):
                continue
            for item in table_data.get("blocks") or []:
                if isinstance(item, dict):
                    texts.append(join_rewrite_text(item.get("text")))
    blocks = payload.get("blocks")
    if isinstance(blocks, dict):
        for item in blocks.values():
            if isinstance(item, dict):
                texts.append(join_rewrite_text(item.get("text")))
    return texts


def sweep_reasons(payload: dict[str, Any], lexicon: set[str]) -> list[str]:
    reasons: list[str] = []
    if call1_is_empty_or_malformed(payload):
        reasons.append("empty_or_malformed_task")
    for text in collected_block_texts(payload):
        if text and has_region_leakage(text, lexicon):
            reasons.append("region_leakage")
            break
    return reasons


def sweep_rewrite_cache(
    cache_dir: Path | str,
    *,
    delete: bool = False,
    lexicon: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Scan per-PMID rewrite caches and optionally delete bad files.

    Args:
        cache_dir: Directory of ``{pmid}.json`` rewrite caches.
        delete: If True, unlink files that fail the sweep.
        lexicon: Anatomy terms; defaults to the core rewrite lexicon.

    Returns:
        list[dict]: One record per bad file with pmid, path, and reasons.
    """
    directory = Path(cache_dir)
    lexicon = lexicon if lexicon is not None else load_anatomy_lexicon(None)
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
            reasons = sweep_reasons(payload, lexicon)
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
    n_leakage = 0
    n_both = 0
    for record in records:
        reasons = set(record.get("reasons") or [])
        has_empty = "empty_or_malformed_task" in reasons
        has_leakage = "region_leakage" in reasons
        if has_empty:
            n_empty += 1
        if has_leakage:
            n_leakage += 1
        if has_empty and has_leakage:
            n_both += 1
    return {
        "n_bad": len(records),
        "n_empty_or_malformed_task": n_empty,
        "n_region_leakage": n_leakage,
        "n_both": n_both,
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
        description="Dry-run or delete empty-task / region-leakage rewrite caches."
    )
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "data/processed/rewrite_cache"),
        help="Directory of per-PMID rewrite JSON files.",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete matching files. Default is a dry run.",
    )
    parser.add_argument(
        "--report",
        default=str(ROOT / "data/processed/rewrite_cache_sweep.json"),
        help="JSON path for the detailed file list.",
    )
    args = parser.parse_args()
    records = sweep_rewrite_cache(args.cache_dir, delete=args.delete)
    action = "deleted" if args.delete else "would_delete"
    report = build_sweep_report(
        records, action=action, cache_dir=args.cache_dir
    )
    report_path = write_sweep_report(report, args.report)
    print(
        f"{action}: {report['n_bad']} files\n"
        f"empty_or_malformed_task: {report['n_empty_or_malformed_task']}\n"
        f"region_leakage: {report['n_region_leakage']}\n"
        f"both: {report['n_both']}\n"
        f"wrote details → {report_path}"
    )


if __name__ == "__main__":
    main()
