"""CLI and concurrency behavior for the text-rewrite benchmark."""

from __future__ import annotations

import threading
import time

from scripts.benchmark_text_rewrite import build_parser, measure_paper, measure_papers
from src.ai.base import UsageMeter
from src.schemas import BlockLabels, BlockTextBundle, PaperTextBundle, TextStructured
from src.text.llm_rewrite import TEXT_ORIGIN_LLM


def _paper(pmid: int) -> PaperTextBundle:
    return PaperTextBundle(
        pmid=pmid,
        pmcid=pmid,
        title=f"Paper {pmid}",
        blocks=[
            BlockTextBundle(
                pmid=pmid,
                pmcid=pmid,
                table_id="T1",
                block_id="default",
                block_labels=BlockLabels(outer="A", inner="B"),
                caption="caption",
            )
        ],
    )


class _SlowFakeRewriter:
    """Minimal rewriter stand-in that records overlapping paper work."""

    def __init__(self, hold_seconds: float = 0.2, shared: "_SlowFakeRewriter | None" = None) -> None:
        self.hold_seconds = hold_seconds
        self.usage_meter = UsageMeter()
        self.n_task_retries = 0
        self.n_table_name_retries = 0
        self.last_text_origins: dict[str, str] = {}
        self._shared = shared or self
        if shared is None:
            self._active = 0
            self._lock = threading.Lock()
            self.max_active = 0

    def rewrite_paper(self, paper: PaperTextBundle) -> dict[str, TextStructured]:
        shared = self._shared
        with shared._lock:
            shared._active += 1
            shared.max_active = max(shared.max_active, shared._active)
        try:
            time.sleep(self.hold_seconds)
        finally:
            with shared._lock:
                shared._active -= 1
        key = f"{paper.blocks[0].table_id}::{paper.blocks[0].block_id}"
        self.last_text_origins = {key: TEXT_ORIGIN_LLM}
        return {key: TextStructured(text="ok", task="task", stimuli="stimuli")}


def test_workers_flag_on_parser():
    args = build_parser().parse_args(
        [
            "run",
            "--fixture",
            "f.json",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "qwen/qwen3.5-9b",
            "--output",
            "out.json",
            "--workers",
            "4",
        ]
    )
    assert args.workers == 4
    default = build_parser().parse_args(
        [
            "run",
            "--fixture",
            "f.json",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "qwen/qwen3.5-9b",
            "--output",
            "out.json",
        ]
    )
    assert default.workers == 1


def test_measure_papers_runs_concurrently_and_preserves_order():
    papers = [_paper(1), _paper(2), _paper(3)]
    shared = _SlowFakeRewriter(hold_seconds=0.25)

    def make_worker() -> _SlowFakeRewriter:
        return _SlowFakeRewriter(hold_seconds=0.25, shared=shared)

    started = time.perf_counter()
    results = measure_papers(
        papers,
        make_rewriter=make_worker,
        workers=3,
    )
    elapsed = time.perf_counter() - started

    assert [result["pmid"] for result in results] == [1, 2, 3]
    assert all(result["error"] is None for result in results)
    assert shared.max_active >= 2
    # Three sequential 0.25s sleeps would be ~0.75s; concurrent should be nearer one sleep.
    assert elapsed < 0.6


def test_measure_paper_records_llm_description():
    rewriter = _SlowFakeRewriter(hold_seconds=0.0)
    result = measure_paper(rewriter, _paper(9))
    assert result["pmid"] == 9
    assert result["llm_descriptions"] == 1
    assert result["fallback_descriptions"] == 0
    assert result["error"] is None
