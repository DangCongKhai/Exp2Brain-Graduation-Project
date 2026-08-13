"""CLI orchestration for the experiment-block dataset pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
import time
import pandas as pd

from src.ids import load_pmcid_paths, resolve_article_paths
from src.inventory import (
    build_inventory,
    coords_index_from_df,
    load_neuroquery_coords,
    read_jsonl,
    write_jsonl,
)
from src.schemas import BlockTextBundle, ExperimentBlockRecord, ValidationStatus
from src.tables.parse_blocks import parse_table_by_id, parse_tables_xml
from src.tables.validate import (
    clear_quarantine_entry,
    reconcile,
    write_quarantine,
)
from src.text.extract_methods import cache_methods, extract_results_mentions
from src.text.llm_rewrite import flatten_text, get_rewriter, load_anatomy_lexicon, quality_ok

logger = logging.getLogger(__name__)

DEFAULT_REPO = Path(__file__).resolve().parents[1]
DEFAULT_ARTICLES = (
    DEFAULT_REPO
    / "pubget_data/pmcidList_ed75c94342822f9a8aeca70888f6c050/articles"
)
DEFAULT_NQ = (
    DEFAULT_REPO
    / "neuroquery_data/data/data-neuroquery_version-1_coordinates.tsv"
)


def step_inventory(args: argparse.Namespace) -> None:
    summary = build_inventory(
        repo_root=Path(args.repo_root),
        neuroquery_tsv=Path(args.neuroquery_tsv),
        articles_root=Path(args.articles_root),
        force_refresh_mapping=args.force_refresh_mapping,
        skip_api=args.skip_api,
    )
    logger.info("Inventory complete: %s", summary)
    print(json.dumps(summary, indent=2))


def step_parse_validate(args: argparse.Namespace) -> None:
    logger.info("Starting parse and validate step")
    t1 = time.time()
    repo = Path(args.repo_root)
    work_queue = read_jsonl(repo / "data/processed/work_queue.jsonl")
    coords_df = load_neuroquery_coords(args.neuroquery_tsv)
    expected_index = coords_index_from_df(coords_df)
    path_index = load_pmcid_paths(repo / "data/mappings/pmcid_paths.json")
    quarantine_dir = repo / "data/quarantine"
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    inventory = []
    quarantine_summary = []
    parsed_blocks_path = repo / "data/processed/parsed_blocks.jsonl"
    parsed_records = []

    ready = [r for r in work_queue if r.get("status") == "ready"]
    if args.limit:
        ready = ready[: args.limit]

    status_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()

    for item in ready:
        pmid = int(item["pmid"])
        pmcid = int(item["pmcid"])
        table_id = str(item["table_id"])
        _article, tables_xml = resolve_article_paths(
            pmcid, path_index, repo_root=repo
        )
        expected = expected_index.get((pmid, table_id), set())

        parsed = None
        try:
            if tables_xml is None:
                result = reconcile(None, expected)
                result["status"] = ValidationStatus.NO_TABLE_IN_XML.value
            else:
                parsed_tables = parse_tables_xml(tables_xml)
                for cand in parsed_tables:
                    if cand.table_id == table_id:
                        parsed = cand
                        break
                    label = (cand.table_label or "").lower().replace(".", "")
                    name = (item.get("table_name") or "").lower().replace(".", "")
                    if name and name in label:
                        parsed = cand
                        break
                result = reconcile(parsed, expected)
        except Exception as exc:
            logger.exception("Parse failed for %s %s", pmid, table_id)
            result = {
                "status": ValidationStatus.PARSE_FAILED.value,
                "parsed": set(),
                "expected": expected,
                "missing": sorted(expected),
                "extra": [],
                "n_blocks": 0,
                "mode": None,
                "error": str(exc),
            }

        status_counts[result["status"]] += 1
        if result.get("mode"):
            mode_counts[result["mode"]] += 1

        inv_row = {
            "pmid": pmid,
            "pmcid": pmcid,
            "table_id": table_id,
            "table_name": item.get("table_name"),
            "validation_status": result["status"],
            "table_mode": result.get("mode"),
            "n_blocks": result.get("n_blocks", 0),
            "n_expected": len(expected),
            "n_parsed": len(result.get("parsed") or []),
            "n_missing": len(result.get("missing") or []),
            "n_extra": len(result.get("extra") or []),
        }
        inventory.append(inv_row)

        inventory.append(inv_row)

        if result["status"] != ValidationStatus.EXACT_MATCH.value:
            write_quarantine(
                quarantine_dir,
                pmid=pmid,
                table_id=table_id,
                tables_xml=tables_xml,
                parsed=parsed,
                result=result,
            )
            quarantine_summary.append(
                {
                    **inv_row,
                    "failure_reason": result["status"],
                }
            )
            # Table-level NeuroQuery fallback for training (still quarantined)
            if expected:
                coords = [list(c) for c in sorted(expected)]
                parsed_records.append(
                    {
                        "pmid": pmid,
                        "pmcid": pmcid,
                        "table_id": table_id,
                        "table_name": item.get("table_name")
                        or (parsed.table_label if parsed else None),
                        "block_id": "nq_table_fallback",
                        "table_mode": (parsed.mode.value if parsed else None),
                        "block_labels": {"outer": None, "inner": None},
                        "coordinates": coords,
                        "n_coordinates": len(coords),
                        "coordinate_space": (
                            parsed.coordinate_space if parsed else "unknown"
                        ),
                        "caption": parsed.caption if parsed else None,
                        "validation_status": result["status"],
                        "granularity": "table",
                    }
                )
            continue

        clear_quarantine_entry(
            quarantine_dir, pmid=pmid, table_id=table_id
        )
        assert parsed is not None
        for block in parsed.blocks:
            parsed_records.append(
                {
                    "pmid": pmid,
                    "pmcid": pmcid,
                    "table_id": table_id,
                    "table_name": item.get("table_name") or parsed.table_label,
                    "block_id": block.block_id,
                    "table_mode": parsed.mode.value,
                    "block_labels": block.labels.model_dump(),
                    "coordinates": [list(c) for c in block.coordinates],
                    "n_coordinates": len(block.coordinates),
                    "coordinate_space": parsed.coordinate_space,
                    "caption": parsed.caption,
                    "validation_status": ValidationStatus.EXACT_MATCH.value,
                    "granularity": "contrast",
                }
            )

    write_jsonl(inventory, repo / "data/processed/table_inventory.jsonl")
    write_jsonl(
        quarantine_summary, repo / "data/processed/quarantine_summary.jsonl"
    )
    write_jsonl(parsed_records, parsed_blocks_path)

    n_exact = status_counts.get(ValidationStatus.EXACT_MATCH.value, 0)
    n_total = sum(status_counts.values()) or 1

    t2 = time.time()
    logger.info("Parse and validate step completed in %s seconds", t2 - t1)
    metrics = {
        "n_tables": n_total,
        "n_exact_match": n_exact,
        "n_tables_failed": n_total - n_exact,
        "reconciliation_rate": round(n_exact / n_total, 4),
        "status_counts": dict(status_counts),
        "mode_counts": dict(mode_counts),
        "n_parsed_blocks": len(parsed_records),
        "parse_time": f"{t2 - t1:.2f} seconds",
    }
    (repo / "data/processed/parse_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


def step_text(args: argparse.Namespace) -> None:
    logger.info("Starting text step")
    repo = Path(args.repo_root)
    path_index = load_pmcid_paths(repo / "data/mappings/pmcid_paths.json")
    parsed_blocks = read_jsonl(repo / "data/processed/parsed_blocks.jsonl")
    if args.limit:
        parsed_blocks = parsed_blocks[: args.limit]

    cache_dir = repo / "data/processed/methods_cache"
    lexicon_path = (
        repo
        / "neuroquery_data/data/data-neuroquery_version-1_termcategories.csv"
    )
    lexicon = load_anatomy_lexicon(lexicon_path if lexicon_path.exists() else None)
    rewriter = get_rewriter(args.rewriter)

    # Prefetch methods once per PMID
    methods_by_pmid: dict[int, dict] = {}
    results_by_key: dict[tuple[int, str], str] = {}
    unique_pmids = {int(r["pmid"]): int(r["pmcid"]) for r in parsed_blocks}
    tables_by_pmid: dict[int, set[str]] = defaultdict(set)
    for r in parsed_blocks:
        tables_by_pmid[int(r["pmid"])].add(str(r["table_id"]))

    for i, (pmid, pmcid) in enumerate(unique_pmids.items()):
        article_xml, _tables = resolve_article_paths(
            pmcid, path_index, repo_root=repo
        )
        if article_xml is None:
            methods_by_pmid[pmid] = {
                "title": "",
                "abstract": "",
                "methods_excerpt": "",
            }
            for tid in tables_by_pmid[pmid]:
                results_by_key[(pmid, tid)] = ""
            continue
        methods_by_pmid[pmid] = cache_methods(article_xml, cache_dir, pmid)
        # Skip per-table results xref scan by default (slow on large JATS);
        # captions + methods + block labels are the primary text sources.
        for tid in tables_by_pmid[pmid]:
            results_by_key[(pmid, tid)] = ""
        if getattr(args, "include_results", False):
            for tid in tables_by_pmid[pmid]:
                results_by_key[(pmid, tid)] = extract_results_mentions(
                    article_xml, tid
                )
        if i and i % 200 == 0:
            logger.info("Cached methods for %d / %d PMIDs", i, len(unique_pmids))

    out_records = []
    rejected = []
    for row in parsed_blocks:
        pmid = int(row["pmid"])
        pmcid = int(row["pmcid"])
        methods = methods_by_pmid.get(
            pmid, {"title": "", "abstract": "", "methods_excerpt": ""}
        )
        results_excerpt = results_by_key.get((pmid, str(row["table_id"])), "")

        labels = row.get("block_labels") or {}
        from src.schemas import BlockLabels

        bundle = BlockTextBundle(
            pmid=pmid,
            pmcid=pmcid,
            table_id=str(row["table_id"]),
            block_id=str(row["block_id"]),
            block_labels=BlockLabels(
                outer=labels.get("outer"), inner=labels.get("inner")
            ),
            caption=row.get("caption"),
            methods_excerpt=methods.get("methods_excerpt", ""),
            results_excerpt=results_excerpt,
            title=methods.get("title", ""),
            abstract_excerpt=(methods.get("abstract") or "")[:400],
        )
        structured = rewriter.rewrite(bundle)
        text = flatten_text(structured)
        ok, reason = quality_ok(text, lexicon)
        if not ok and reason == "region_leakage":
            structured.task_description = (
                f"fMRI experiment examining the contrast "
                f"{structured.contrast_description}."
            )
            text = flatten_text(structured)
            ok, reason = quality_ok(text, lexicon)

        record = {
            **row,
            "text": text,
            "text_structured": structured.model_dump(),
            "text_sources": {
                "caption": bundle.caption,
                "methods_excerpt": bundle.methods_excerpt[:500],
                "results_excerpt": results_excerpt,
                "title": bundle.title,
                "abstract_excerpt": bundle.abstract_excerpt,
            },
            "granularity": "contrast",
            "text_quality": reason,
        }
        if ok:
            out_records.append(record)
        else:
            rejected.append({**record, "reject_reason": reason})

    write_jsonl(out_records, repo / "data/processed/blocks_with_text.jsonl")
    write_jsonl(rejected, repo / "data/processed/text_rejected.jsonl")
    print(
        json.dumps(
            {"n_kept": len(out_records), "n_rejected": len(rejected)},
            indent=2,
        )
    )


def assign_splits(
    records: list[dict],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> list[dict]:
    by_pmid: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        by_pmid[int(rec["pmid"])].append(rec)

    pmids = sorted(by_pmid.keys())
    rng = random.Random(seed)
    rng.shuffle(pmids)

    # Stratify lightly by block count buckets
    pmids.sort(key=lambda p: len(by_pmid[p]))
    # re-shuffle within terciles
    n = len(pmids)
    chunks = [pmids[: n // 3], pmids[n // 3 : 2 * n // 3], pmids[2 * n // 3 :]]
    ordered = []
    for chunk in chunks:
        rng.shuffle(chunk)
        ordered.extend(chunk)

    n_train = int(len(ordered) * ratios[0])
    n_val = int(len(ordered) * ratios[1])
    split_of = {}
    for i, pmid in enumerate(ordered):
        if i < n_train:
            split_of[pmid] = "train"
        elif i < n_train + n_val:
            split_of[pmid] = "val"
        else:
            split_of[pmid] = "test"

    out = []
    for pmid, recs in by_pmid.items():
        split = split_of.get(pmid, "train")
        for rec in recs:
            rec = dict(rec)
            rec["split"] = split
            out.append(rec)
    return out


def step_export(args: argparse.Namespace) -> None:
    repo = Path(args.repo_root)
    records = read_jsonl(repo / "data/processed/blocks_with_text.jsonl")
    if not records:
        # Allow export from parsed blocks without text during early runs
        records = read_jsonl(repo / "data/processed/parsed_blocks.jsonl")
        for rec in records:
            rec.setdefault("text", "")
            rec.setdefault("text_structured", {})
            rec.setdefault("text_sources", {})
            rec.setdefault("granularity", "contrast")

    records = assign_splits(records, seed=args.seed)
    # Normalize to ExperimentBlockRecord fields
    final = []
    for rec in records:
        final.append(
            ExperimentBlockRecord(
                pmid=int(rec["pmid"]),
                pmcid=int(rec["pmcid"]),
                table_id=str(rec["table_id"]),
                table_name=rec.get("table_name"),
                block_id=str(rec["block_id"]),
                table_mode=rec["table_mode"],
                block_labels=rec.get("block_labels") or {},
                n_coordinates=int(rec.get("n_coordinates") or len(rec.get("coordinates") or [])),
                coordinates=rec.get("coordinates") or [],
                coordinate_space=rec.get("coordinate_space") or "unknown",
                text=rec.get("text") or "",
                text_structured=rec.get("text_structured") or {},
                text_sources=rec.get("text_sources") or {},
                validation_status=rec.get("validation_status")
                or ValidationStatus.EXACT_MATCH.value,
                granularity=rec.get("granularity") or "contrast",
                split=rec.get("split") or "train",
            ).model_dump()
        )

    jsonl_path = repo / "data/processed/experiment_blocks.jsonl"
    write_jsonl(final, jsonl_path)

    # Derive Parquet from JSONL
    df = pd.DataFrame(final)
    for col in ("block_labels", "coordinates", "text_structured", "text_sources"):
        if col in df.columns:
            df[col] = df[col].apply(lambda x: json.dumps(x, ensure_ascii=False))
    parquet_path = repo / "data/processed/experiment_blocks.parquet"
    df.to_parquet(parquet_path, index=False)

    summary = {
        "n_blocks": len(final),
        "n_pmids": df["pmid"].nunique() if len(df) else 0,
        "splits": df["split"].value_counts().to_dict() if len(df) else {},
        "jsonl": str(jsonl_path),
        "parquet": str(parquet_path),
    }
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Experiment-block dataset pipeline")
    p.add_argument("--repo-root", type=Path, default=DEFAULT_REPO)
    p.add_argument("--neuroquery-tsv", type=Path, default=DEFAULT_NQ)
    p.add_argument("--articles-root", type=Path, default=DEFAULT_ARTICLES)
    p.add_argument(
        "--step",
        choices=["inventory", "parse", "text", "export", "all"],
        required=True,
    )
    p.add_argument("--skip-api", action="store_true", help="Do not call NCBI ID API")
    p.add_argument("--force-refresh-mapping", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--rewriter", choices=["heuristic", "openai"], default="heuristic")
    p.add_argument(
        "--include-results",
        action="store_true",
        help="Include Results paragraphs that xref the table (slower)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.step in {"inventory", "all"}:
        step_inventory(args)
    if args.step in {"parse", "all"}:
        step_parse_validate(args)
    if args.step in {"text", "all"}:
        step_text(args)
    if args.step in {"export", "all"}:
        step_export(args)


if __name__ == "__main__":
    main()
