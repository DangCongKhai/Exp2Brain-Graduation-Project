"""Optional paraphrase variants for experiment-block sentences."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from pydantic import BaseModel, Field, ValidationError

from src.ai import get_json_client
from src.ai.base import JSONClient, UsageMeter
from src.schemas import ParaphraseLLMResponse

logger = logging.getLogger(__name__)

_PARAPHRASE_SYSTEM = """\
You paraphrase one neuroimaging contrast sentence.
Return JSON only. No markdown fences or commentary.
"""

_PARAPHRASE_INSTRUCTIONS = """\
# Role & Task
Write four paraphrases of the given contrast sentence. Each paraphrase is one fluent sentence.

# Output Format
Return valid JSON ONLY:
{"variants": ["...", "...", "...", "..."]}

# Styles, in this order
1. Compact contrast-first: lead with the comparison and keep the sentence short.
2. Reordered syntax: move the task clause or switch active and passive voice.
3. Query-style: phrase it like a short search query for this contrast.
4. Explicit descriptive: spell the comparison out in different wording.

# Critical Constraints
- Keep the exact comparison direction. Do not swap which condition is greater, higher, or the baseline.
- Keep every task name and condition name from the original sentence.
- Do not add brain regions, coordinates, or anatomical terms that are not already in the original sentence.
- Do not copy the original sentence unchanged.
- variants must contain exactly four strings.
"""

_TOKEN = re.compile(r"[a-z0-9]+")
_NEAR_DUPLICATE_JACCARD = 0.85


class CachedBlockParaphrase(BaseModel):
    source_text_hash: str
    variants: list[str] = Field(default_factory=list)


class CachedPaperParaphrase(BaseModel):
    pmid: int
    fingerprint: str
    blocks: dict[str, CachedBlockParaphrase] = Field(default_factory=dict)


class ParaphraseRunStats(BaseModel):
    n_blocks: int = 0
    n_cache_hits: int = 0
    n_generated: int = 0
    variant_counts: dict[str, int] = Field(default_factory=dict)


def paraphrase_cache_fingerprint(*, provider: str, model: str = "") -> str:
    """Hash the paraphrase prompt, schema, provider, and model.

    Args:
        provider (str): JSON client provider name.
        model (str): Model id stored on the client.

    Returns:
        str: SHA-256 hex digest.
    """
    schema_fields = ",".join(ParaphraseLLMResponse.model_fields)
    payload = "\n".join(
        [
            _PARAPHRASE_SYSTEM,
            _PARAPHRASE_INSTRUCTIONS,
            provider,
            model,
            schema_fields,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def block_cache_key(table_id: str, block_id: str) -> str:
    return f"{table_id}::{block_id}"


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def _word_count(text: str) -> int:
    return len(text.split())


def filter_paraphrase_variants(
    original_text: str,
    raw_variants: list[str],
    max_variants: int = 4,
) -> list[str]:
    """Keep the original sentence plus paraphrases that are distinct enough.

    Args:
        original_text (str): Sentence that training already uses.
        raw_variants (list[str]): Candidate paraphrases from one model call.
        max_variants (int): Maximum number of paraphrases to append.

    Returns:
        list[str]: Original sentence first, then accepted paraphrases.
        The list may be shorter than ``max_variants + 1``.
    """
    kept = [original_text]
    kept_tokens = [_tokens(original_text)]
    kept_normalized = {_normalized(original_text)}
    original_words = _word_count(original_text)
    word_limit = max(50, 2 * original_words)
    for raw_variant in raw_variants:
        if len(kept) >= max_variants + 1:
            break
        variant = " ".join(str(raw_variant).split())
        if not variant:
            continue
        normalized = _normalized(variant)
        if normalized in kept_normalized:
            continue
        words = _word_count(variant)
        if words < 4 or words > word_limit:
            continue
        tokens = _tokens(variant)
        if any(_jaccard(tokens, previous) > _NEAR_DUPLICATE_JACCARD for previous in kept_tokens):
            continue
        kept.append(variant)
        kept_tokens.append(tokens)
        kept_normalized.add(normalized)
    return kept


def _load_paper_cache(path: Path, fingerprint: str) -> CachedPaperParaphrase | None:
    if not path.exists():
        return None
    try:
        payload = CachedPaperParaphrase.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError, ValidationError):
        logger.warning("Could not read paraphrase cache %s; ignoring", path)
        return None
    if payload.fingerprint != fingerprint:
        return None
    return payload


def _request_paraphrases(
    client: JSONClient, original_text: str, usage_meter: UsageMeter
) -> list[str]:
    user_prompt = json.dumps({"text": original_text}, ensure_ascii=False)
    data: dict = {}
    for _attempt in range(2):
        data = client.generate_json(
            system_prompt=_PARAPHRASE_SYSTEM + "\n" + _PARAPHRASE_INSTRUCTIONS,
            user_prompt=user_prompt,
            temperature=0.3,
            response_format=ParaphraseLLMResponse,
        )
        usage_meter.add(
            getattr(client, "last_usage", None), job="llm_paraphrase_block"
        )
        parse_ok = bool(getattr(client, "last_parse_ok", True))
        schema_ok = bool(getattr(client, "last_schema_ok", True))
        if parse_ok and schema_ok:
            break
    return [str(item) for item in data.get("variants") or []]


def _paraphrase_paper(
    pmid: int,
    paper_rows: list[dict],
    *,
    cache_path: Path,
    fingerprint: str,
    client: JSONClient,
    usage_meter: UsageMeter,
    force: bool,
) -> tuple[list[dict], int, int]:
    cached = None if force else _load_paper_cache(cache_path, fingerprint)
    stored = dict(cached.blocks) if cached is not None else {}
    if force:
        existing = _load_paper_cache(cache_path, fingerprint)
        stored_for_save = dict(existing.blocks) if existing is not None else {}
    else:
        stored_for_save = dict(stored)
    hits = 0
    generated = 0
    updated_rows: list[dict] = []
    for row in paper_rows:
        text = str(row.get("text") or "")
        key = block_cache_key(str(row.get("table_id")), str(row.get("block_id")))
        text_hash = source_text_hash(text)
        cached_block = stored.get(key)
        if (
            not force
            and cached_block is not None
            and cached_block.source_text_hash == text_hash
        ):
            variants = list(cached_block.variants)
            hits += 1
        elif not text.strip():
            variants = [text]
        else:
            raw_variants = _request_paraphrases(client, text, usage_meter)
            variants = filter_paraphrase_variants(text, raw_variants)
            generated += 1
        stored_for_save[key] = CachedBlockParaphrase(
            source_text_hash=text_hash,
            variants=variants,
        )
        updated = dict(row)
        updated["text_variants"] = variants
        updated_rows.append(updated)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = CachedPaperParaphrase(
        pmid=pmid,
        fingerprint=fingerprint,
        blocks=stored_for_save,
    )
    cache_path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return updated_rows, hits, generated


def paraphrase_blocks_cached(
    rows: list[dict],
    *,
    cache_dir: Path | str,
    provider: str,
    fingerprint: str,
    usage_meter: UsageMeter | None = None,
    force: bool = False,
    max_workers: int = 1,
    show_progress: bool = False,
    client_factory: Callable[[], JSONClient] | None = None,
) -> tuple[list[dict], ParaphraseRunStats]:
    """Paraphrase every block, reusing a per-PMID cache when the text is unchanged.

    Args:
        rows (list[dict]): Experiment-block rows that already have ``text``.
        cache_dir (Path | str): Directory of ``{pmid}.json`` cache files.
        provider (str): JSON client provider used when ``client_factory`` is omitted.
        fingerprint (str): Prompt and model hash required for a cache hit.
        usage_meter (UsageMeter | None): Receives ``llm_paraphrase_block`` token counts.
        force (bool): Ignore cached variants and call the model again.
        max_workers (int): Papers paraphrased at once.
        show_progress (bool): Show a tqdm bar over blocks.
        client_factory (Callable[[], JSONClient] | None): Builds one client per worker.

    Returns:
        tuple: Rows in input order with ``text_variants``, and run counts.
    """
    cache_root = Path(cache_dir)
    meter = usage_meter if usage_meter is not None else UsageMeter()
    factory = client_factory or (lambda: get_json_client(provider))
    grouped: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[int(row["pmid"])].append((index, row))
    papers = list(grouped.items())
    progress = None
    if show_progress:
        from tqdm import tqdm

        progress = tqdm(total=len(rows), desc="Paraphrasing blocks")
    progress_lock = Lock()
    meter_lock = Lock()

    def _advance(count: int) -> None:
        if progress is None:
            return
        with progress_lock:
            progress.update(count)

    def job(
        pmid: int, indexed_rows: list[tuple[int, dict]]
    ) -> tuple[int, list[tuple[int, dict]], int, int, UsageMeter]:
        worker_meter = UsageMeter()
        client = factory()
        updated_rows, hits, generated = _paraphrase_paper(
            pmid,
            [row for _index, row in indexed_rows],
            cache_path=cache_root / f"{pmid}.json",
            fingerprint=fingerprint,
            client=client,
            usage_meter=worker_meter,
            force=force,
        )
        paired = [
            (index, updated)
            for (index, _row), updated in zip(indexed_rows, updated_rows)
        ]
        _advance(len(paired))
        return pmid, paired, hits, generated, worker_meter

    results: list[dict | None] = [None] * len(rows)
    total_hits = 0
    total_generated = 0
    workers = max(1, int(max_workers))
    try:
        if workers == 1:
            for pmid, indexed_rows in papers:
                _pmid, paired, hits, generated, worker_meter = job(pmid, indexed_rows)
                total_hits += hits
                total_generated += generated
                with meter_lock:
                    _absorb_usage(meter, worker_meter)
                for index, updated in paired:
                    results[index] = updated
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(job, pmid, indexed_rows)
                    for pmid, indexed_rows in papers
                ]
                for future in as_completed(futures):
                    _pmid, paired, hits, generated, worker_meter = future.result()
                    total_hits += hits
                    total_generated += generated
                    with meter_lock:
                        _absorb_usage(meter, worker_meter)
                    for index, updated in paired:
                        results[index] = updated
    finally:
        if progress is not None:
            progress.close()

    ordered = [row for row in results if row is not None]
    histogram = Counter(str(len(row.get("text_variants") or [])) for row in ordered)
    stats = ParaphraseRunStats(
        n_blocks=len(ordered),
        n_cache_hits=total_hits,
        n_generated=total_generated,
        variant_counts=dict(histogram),
    )
    return ordered, stats


def _absorb_usage(target: UsageMeter, source: UsageMeter) -> None:
    for job_name, usage in source.by_job.items():
        target.add(usage, job=job_name)
