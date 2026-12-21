#!/usr/bin/env python3
"""Re-score stored rewrite sentences without calling the model again."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_paths import DEFAULT_DATASET_NAME, resolve_dataset_paths
from src.inventory import read_jsonl, write_jsonl
from src.schemas import construct_abbreviations
from src.text.llm_rewrite import (
    TEXT_ORIGIN_LITERAL,
    TEXT_ORIGIN_LLM,
    _abbreviations_found_in_source,
    _task_named_in_sentence,
    block_text_key,
)
from src.text.relation import (
    build_block_relation,
    fidelity_missing_fragment,
    literal_relation_sentence,
    relation_fidelity,
)


def _label_text(block_labels: dict | None) -> str:
    labels = block_labels or {}
    return f"{labels.get('outer') or ''} {labels.get('inner') or ''}".strip()


def _paper_source(row: dict) -> str:
    sources = row.get("text_sources") or {}
    parts = [
        sources.get("title"),
        sources.get("abstract_excerpt"),
        sources.get("methods_excerpt"),
        sources.get("caption"),
        row.get("caption"),
        row.get("table_notes"),
    ]
    return "\n".join(str(part) for part in parts if part)


def _load_cache(cache_dir: Path, pmid: int, loaded: dict[int, dict | None]) -> dict | None:
    if pmid in loaded:
        return loaded[pmid]
    path = cache_dir / f"{pmid}.json"
    if not path.exists():
        loaded[pmid] = None
        return None
    loaded[pmid] = json.loads(path.read_text(encoding="utf-8"))
    return loaded[pmid]


def _abbreviations_for_row(row: dict, cache: dict | None) -> dict[str, str]:
    raw = {}
    if cache is not None:
        raw = (cache.get("call1") or {}).get("abbreviations") or {}
    abbreviations = construct_abbreviations(raw)
    source = _paper_source(row)
    if source.strip():
        return _abbreviations_found_in_source(abbreviations, source)
    return abbreviations


def _task_for_fallback(row: dict, cache: dict | None) -> str:
    structured = row.get("text_structured") or {}
    task = str(structured.get("task") or "").strip()
    if task:
        return task
    experiments = []
    if cache is not None:
        experiments = (cache.get("call1") or {}).get("experiments") or []
    return _task_named_in_sentence(str(row.get("text") or ""), experiments)


def recheck_fidelity(repo: Path, dataset_name: str = DEFAULT_DATASET_NAME) -> None:
    """Clear false fallbacks and rewrite the failure log from stored sentences.

    Args:
        repo (Path): Repository root.
        dataset_name (str): Dataset folder under ``data/``.
    """
    processed = resolve_dataset_paths(repo, dataset_name).processed
    blocks_path = processed / "blocks_with_text.jsonl"
    rows = read_jsonl(blocks_path)
    cache_dir = processed / "rewrite_cache"
    caches: dict[int, dict | None] = {}
    failures: list[dict] = []
    reasons: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()
    rescued = 0
    still_failed = 0
    cache_paths_to_write: set[int] = set()

    for row in rows:
        fallback = str(row.get("fallback_text") or "").strip()
        origin = str((row.get("text_sources") or {}).get("rewrite_origin") or "")
        if not fallback and origin != TEXT_ORIGIN_LITERAL:
            continue
        pmid = int(row["pmid"])
        cache = _load_cache(cache_dir, pmid, caches)
        relation = build_block_relation(
            row.get("block_labels"),
            row.get("caption") or (row.get("text_sources") or {}).get("caption"),
        )
        label_text = _label_text(row.get("block_labels"))
        abbreviations = _abbreviations_for_row(row, cache)
        sentence = str(row.get("text") or "")
        ok, reason = relation_fidelity(
            sentence,
            relation,
            abbreviations=abbreviations,
            label_text=label_text,
        )
        structured = dict(row.get("text_structured") or {})
        sources = dict(row.get("text_sources") or {})
        if ok:
            row["fallback_text"] = ""
            structured["fallback_text"] = ""
            sources["rewrite_origin"] = TEXT_ORIGIN_LLM
            rescued += 1
        else:
            rebuilt = literal_relation_sentence(
                _task_for_fallback(row, cache),
                relation,
            )
            row["fallback_text"] = rebuilt
            structured["fallback_text"] = rebuilt
            sources["rewrite_origin"] = TEXT_ORIGIN_LITERAL
            missing = fidelity_missing_fragment(
                sentence,
                relation,
                abbreviations=abbreviations,
                label_text=label_text,
            )
            failures.append(
                {
                    "pmid": pmid,
                    "pmcid": row.get("pmcid"),
                    "table_id": row.get("table_id"),
                    "block_id": row.get("block_id"),
                    "reason": reason,
                    "missing": missing,
                    "text": sentence,
                    "fallback_text": rebuilt,
                }
            )
            reasons[reason] += 1
            missing_counts[missing] += 1
            still_failed += 1
        row["text_structured"] = structured
        row["text_sources"] = sources
        cache_paths_to_write.add(pmid)

    failures_by_pmid: dict[int, list[dict]] = {}
    for failure in failures:
        failures_by_pmid.setdefault(int(failure["pmid"]), []).append(failure)
    rows_by_pmid: dict[int, list[dict]] = {}
    for row in rows:
        rows_by_pmid.setdefault(int(row["pmid"]), []).append(row)

    for pmid in cache_paths_to_write:
        cache = caches.get(pmid)
        if not cache:
            continue
        blocks = cache.get("blocks") or {}
        origins = cache.get("text_origins") or {}
        for row in rows_by_pmid.get(pmid, []):
            key = block_text_key(str(row["table_id"]), str(row["block_id"]))
            stored = blocks.get(key)
            if not isinstance(stored, dict):
                continue
            stored["fallback_text"] = row.get("fallback_text") or ""
            origins[key] = (row.get("text_sources") or {}).get(
                "rewrite_origin", TEXT_ORIGIN_LLM
            )
        cache["blocks"] = blocks
        cache["text_origins"] = origins
        cache["fidelity_failures"] = failures_by_pmid.get(pmid, [])
        path = cache_dir / f"{pmid}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    write_jsonl(rows, blocks_path)
    write_jsonl(failures, processed / "fidelity_failures.jsonl")
    print(f"rescued {rescued}")
    print(f"still_failed {still_failed}")
    print(f"reasons {dict(reasons)}")
    print("top_missing")
    for token, count in missing_counts.most_common(15):
        print(f"  {count:5} {token}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args()
    recheck_fidelity(args.repo_root, args.dataset)


if __name__ == "__main__":
    main()
