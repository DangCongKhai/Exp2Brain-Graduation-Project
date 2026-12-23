#!/usr/bin/env python3
"""Benchmark the production text rewriter with a portable sample of papers."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.base import UsageMeter
from src.dataset_paths import DEFAULT_DATASET_NAME, resolve_dataset_paths
from src.ai.local import LocalJSONClient
from src.schemas import BlockTextBundle, PaperTextBundle
from src.text.llm_rewrite import (
    TEXT_ORIGIN_LLM,
    LLMRewriter,
    flatten_text,
    rewrite_cache_fingerprint,
)

FIXTURE_VERSION = 1


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_fixture(args: argparse.Namespace) -> int:
    processed = resolve_dataset_paths(ROOT, args.dataset).processed
    if args.parsed_blocks is None:
        args.parsed_blocks = processed / "parsed_blocks.jsonl"
    if args.methods_cache is None:
        args.methods_cache = processed / "methods_cache"
    if args.samples < 1:
        raise ValueError("--samples must be at least 1.")
    if args.output.resolve() == args.parsed_blocks.resolve():
        raise ValueError("Use a different path for --output and --parsed-blocks.")
    block_fields = BlockTextBundle.model_fields
    by_pmid: dict[int, list[BlockTextBundle]] = defaultdict(list)
    with args.parsed_blocks.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            data = {field: row[field] for field in block_fields if field in row}
            data["block_labels"] = row.get("block_labels") or {}
            data["table_notes"] = row.get("table_notes") or ""
            block = BlockTextBundle.model_validate(data)
            by_pmid[block.pmid].append(block)

    eligible = sorted(pmid for pmid in by_pmid if (args.methods_cache / f"{pmid}.json").is_file())
    if len(eligible) < args.samples:
        raise ValueError(
            f"Only {len(eligible)} papers are available for {args.samples} requested. Each paper needs "
            f"parsed blocks and a file in {args.methods_cache}. Run prepare on the Mac with the data."
        )
    count = min(len(eligible), args.samples + 1)
    selected = random.Random(args.seed).sample(eligible, count)

    papers = []
    for pmid in selected:
        blocks = by_pmid[pmid]
        methods_file = args.methods_cache / f"{pmid}.json"
        methods = json.loads(methods_file.read_text(encoding="utf-8"))
        papers.append(
            PaperTextBundle(
                pmid=pmid,
                pmcid=blocks[0].pmcid,
                title=methods.get("title") or "",
                abstract_excerpt=(methods.get("abstract") or "")[:400],
                methods_excerpt=(methods.get("methods_excerpt") or "")[:4000],
                blocks=blocks,
            ).model_dump(mode="json")
        )

    measured = papers[:args.samples]
    warmup = papers[args.samples] if len(papers) > args.samples else None
    write_json(args.output, {
        "version": FIXTURE_VERSION,
        "seed": args.seed,
        "papers": measured,
        "warmup_paper": warmup,
    })
    tables = sum(len({block["table_id"] for block in paper["blocks"]}) for paper in measured)
    blocks = sum(len(paper["blocks"]) for paper in measured)
    print(
        f"Saved {len(measured)} measured papers, {tables} tables, and {blocks} contrast blocks "
        f"to {args.output} ({args.output.stat().st_size:,} bytes)."
    )
    if warmup is not None:
        print(f"The fixture includes one extra warmup paper (PMID {warmup['pmid']}).")
    return 0


def measure_paper(rewriter: LLMRewriter, paper: PaperTextBundle) -> dict:
    rewriter.usage_meter = UsageMeter()
    task_retries_before = rewriter.n_task_retries
    table_retries_before = rewriter.n_table_name_retries
    start = perf_counter()
    error = None
    try:
        # The production rewriter prints context at every paper; keep the benchmark output compact.
        with redirect_stdout(StringIO()):
            rewritten = rewriter.rewrite_paper(paper)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        rewritten = {}
    seconds = perf_counter() - start

    descriptions = {key for key, text in rewritten.items() if flatten_text(text)}
    llm_blocks = sum(rewriter.last_text_origins.get(key) == TEXT_ORIGIN_LLM for key in descriptions)
    return {
        "pmid": paper.pmid,
        "seconds": seconds,
        "tables": len({block.table_id for block in paper.blocks}),
        "blocks": len(paper.blocks),
        "nonempty_descriptions": len(descriptions),
        "llm_descriptions": llm_blocks,
        "fallback_descriptions": len(descriptions) - llm_blocks,
        "paper_retries": rewriter.n_task_retries - task_retries_before,
        "table_retries": rewriter.n_table_name_retries - table_retries_before,
        "paper_calls": rewriter.usage_meter.job("rewrite_paper"),
        "table_calls": rewriter.usage_meter.job("rewrite_table"),
        "error": error,
    }


def measure_papers(
    papers: list[PaperTextBundle],
    *,
    make_rewriter: Callable[[], object],
    workers: int = 1,
) -> list[dict]:
    """Rewrite papers with up to ``workers`` papers in flight.

    Args:
        papers: Papers in the order they should appear in the report.
        make_rewriter: Factory that returns a fresh rewriter per worker thread.
            Sharing one ``LLMRewriter`` across threads is unsafe because usage
            meters and retry counters are mutated during each call.
        workers: Maximum papers in flight. ``1`` keeps the sequential path and
            stops after the first paper error.

    Returns:
        list[dict]: One ``measure_paper`` result per input paper, same order.
    """
    worker_count = max(1, int(workers))
    if worker_count == 1:
        rewriter = make_rewriter()
        results: list[dict] = []
        for paper in papers:
            result = measure_paper(rewriter, paper)
            results.append(result)
            if result["error"] is not None:
                break
        return results

    results_by_index: list[dict | None] = [None] * len(papers)

    def job(index: int, paper: PaperTextBundle) -> tuple[int, dict]:
        return index, measure_paper(make_rewriter(), paper)

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(job, index, paper) for index, paper in enumerate(papers)
        ]
        for future in as_completed(futures):
            index, result = future.result()
            results_by_index[index] = result
            status = "error" if result["error"] else "ok"
            print(
                f"[{index + 1}/{len(papers)}] PMID {result['pmid']} {status}: "
                f"{result['seconds']:.2f} s, "
                f"{result['llm_descriptions']}/{result['blocks']} blocks from the model, "
                f"{result['fallback_descriptions']} from fallback",
                flush=True,
            )
    return [result for result in results_by_index if result is not None]


def run_benchmark(args: argparse.Namespace) -> int:
    if args.fixture.resolve() == args.output.resolve():
        raise ValueError("Use a different path for --output and --fixture.")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    if not isinstance(fixture, dict) or fixture.get("version") != FIXTURE_VERSION:
        raise ValueError(f"Unsupported fixture version in {args.fixture}. Run prepare again.")
    papers = [PaperTextBundle.model_validate(row) for row in fixture.get("papers", [])]
    if not papers or any(not paper.blocks for paper in papers):
        raise ValueError("The fixture must contain papers with contrast blocks.")

    client = LocalJSONClient(base_url=args.base_url, model=args.model)

    def make_rewriter() -> LLMRewriter:
        return LLMRewriter(client=client)

    rewriter = make_rewriter()
    warmup = None
    if not args.no_warmup and fixture.get("warmup_paper"):
        paper = PaperTextBundle.model_validate(fixture["warmup_paper"])
        print(f"Warming up with PMID {paper.pmid}.", flush=True)
        warmup = measure_paper(rewriter, paper)

    error = warmup["error"] if warmup else None
    start = perf_counter()
    results: list[dict] = []
    if error is None:
        print(
            f"Measuring {len(papers)} papers with {args.workers} worker(s).",
            flush=True,
        )
        if args.workers == 1:
            for index, paper in enumerate(papers, 1):
                print(f"[{index}/{len(papers)}] PMID {paper.pmid}", flush=True)
                result = measure_paper(rewriter, paper)
                results.append(result)
                error = result["error"]
                if error is not None:
                    break
                print(
                    f"  {result['seconds']:.2f} s, {result['llm_descriptions']}/{result['blocks']} "
                    f"blocks from the model, {result['fallback_descriptions']} from fallback",
                    flush=True,
                )
        else:
            results = measure_papers(
                papers,
                make_rewriter=make_rewriter,
                workers=args.workers,
            )
            error = next(
                (result["error"] for result in results if result["error"] is not None),
                None,
            )
    seconds = perf_counter() - start

    completed = [result for result in results if result["error"] is None]
    usage = [result[stage] for result in results for stage in ("paper_calls", "table_calls")]
    descriptions = sum(result["llm_descriptions"] for result in completed)
    completion_tokens = sum(item["completion_tokens"] for item in usage)
    report = {
        "model": client.model,
        "fixture_sha256": sha256(raw).hexdigest(),
        "rewrite_prompt_sha256": rewrite_cache_fingerprint(rewriter_kind="locally"),
        "workers": args.workers,
        "papers_requested": len(papers),
        "papers_completed": len(completed),
        "seconds": seconds,
        "median_paper_seconds": median([result["seconds"] for result in completed]) if completed else None,
        "llm_descriptions_per_minute": descriptions * 60 / seconds if completed else None,
        "llm_descriptions": descriptions,
        "fallback_descriptions": sum(result["fallback_descriptions"] for result in completed),
        "completed_model_calls": sum(item["n_calls"] for item in usage),
        "prompt_tokens": sum(item["prompt_tokens"] for item in usage),
        "completion_tokens": completion_tokens,
        "effective_completion_tokens_per_second": completion_tokens / seconds if completion_tokens else None,
        "error": error,
        "warmup": warmup,
        "papers": results,
    }
    write_json(args.output, report)
    print(f"Completed {len(completed)}/{len(papers)} papers in {seconds:.2f} s. Report: {args.output}")
    if error is not None:
        print(error, file=sys.stderr)
    return int(error is not None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Export an input fixture on the machine with the paper data.")
    prepare.add_argument("--samples", type=int, default=20, help="Number of papers to measure (default: 20).")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--dataset", default=DEFAULT_DATASET_NAME)
    prepare.add_argument("--parsed-blocks", type=Path, default=None)
    prepare.add_argument("--methods-cache", type=Path, default=None)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(handler=prepare_fixture)

    run = commands.add_parser("run", help="Time fresh rewrites against an OpenAI-compatible endpoint.")
    run.add_argument("--fixture", type=Path, required=True)
    run.add_argument("--base-url", required=True, help="Server URL including /v1.")
    run.add_argument("--model", required=True, help="Model ID reported by the server.")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--no-warmup", action="store_true", help="Skip the extra warmup paper in the fixture.")
    run.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Papers to rewrite concurrently (default: 1). Each worker shares the same API client.",
    )
    run.set_defaults(handler=run_benchmark)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
