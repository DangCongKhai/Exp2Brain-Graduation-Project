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
from src.schemas import BlockRelation, ParaphraseLLMResponse, ParaphraseVariant
from src.text.relation import (
    RelationKind,
    build_block_relation,
    declares_hidden_swap,
    generic_phrase_keeps_word,
    paraphrase_keeps_relation,
    phrase_is_synonym,
    side_is_generic,
)

logger = logging.getLogger(__name__)

_PARAPHRASE_SYSTEM = """\
You paraphrase one neuroimaging contrast sentence.
Return JSON only. No markdown fences or commentary.
"""

_PARAPHRASE_INSTRUCTIONS = """\
# Task
Paraphrase one contrast sentence from a neuroimaging table.
Write up to 10 variants, each 2 to 25 words. Fewer is fine; skip near-copies.

# Input
{"text": "...", "relation": {relation_kind, operator, left, right, factor,
covariates, map_kind, seed}}

# Output
JSON only:
{"variants": [{"text": "...", "left_phrase": "...", "right_phrase": "...",
               "task_phrase": "..."}]}
Each phrase is copied exactly from your text: the words you used for the left
side, the right side, and the task. Use "" if absent. For a main effect,
left_phrase is the factor; for an association, the covariate.

# Relation rules
- ">": the left side stays greater. You may mirror it ("B lower than A") or
  write "A minus B". "<" is the reverse.
- "vs": no greater or less words.
- MAIN_EFFECT: keep "main effect of <factor>".
- ASSOCIATION: keep "correlated with" or "associated with". Do not add a sign.
- CONNECTIVITY: keep "connectivity" and the seed region.
- UNSPECIFIED: add no direction, main effect, or correlation.
- Add no regions, coordinates, statistics, or groups.

# Names
- Up to 4 variants may use synonyms for condition or task names. A synonym
  keeps the same meaning and specificity.
  Good: story -> narrative, math -> arithmetic, faces -> face images.
  Bad: story -> speech (broader), math -> subtraction (narrower).
- Never change task, rest, baseline, control, fixation, or null.
- Up to 2 variants may omit the task name, only if both sides are specific.

# Style
Vary word order and direction words (greater, higher, exceeded / lower, weaker).
Do not copy the input. Do not start with "Activation was".

# Example
Input: {"text": "Story greater than math in the language task.",
        "relation": {"operator": ">", "left": "story", "right": "math", ...}}
Output:
{"variants": [
 {"text": "Math lower than story in the language task.",
  "left_phrase": "story", "right_phrase": "math", "task_phrase": "language task"},
 {"text": "Narrative greater than arithmetic in the language comprehension task.",
  "left_phrase": "narrative", "right_phrase": "arithmetic",
  "task_phrase": "language comprehension task"},
 {"text": "Story minus math.",
  "left_phrase": "story", "right_phrase": "math", "task_phrase": ""}
]}
Rejected: "Math greater than story..." (sign flipped), "Story vs math..."
(">" became "vs"), "Speech greater than math..." (broader synonym).
"""
_MAX_SYNONYM_VARIANTS = 4
_MAX_TASK_FREE_VARIANTS = 2
_MIN_VARIANT_WORDS = 2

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
    n_variants_dropped_relation: int = 0
    n_variants_dropped_phrase: int = 0
    n_synonym_variants: int = 0


class ParaphraseFilterCounts(BaseModel):
    """How many candidates the paraphrase filter dropped or kept as synonyms."""

    n_dropped_relation: int = 0
    n_dropped_phrase: int = 0
    n_synonym_variants: int = 0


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
    raw_variants: list[ParaphraseVariant | str | dict],
    *,
    relation: BlockRelation | None = None,
    task_name: str = "",
    abbreviations: dict[str, str] | None = None,
    max_variants: int = 10,
) -> tuple[list[str], ParaphraseFilterCounts]:
    """Keep the original sentence plus paraphrases that still state the relation.

    Args:
        original_text (str): Sentence that training already uses.
        raw_variants (list[ParaphraseVariant | str | dict]): Candidates from one call.
        relation (BlockRelation | None): Question the paraphrases must keep.
            Length and near-copy checks still run when this is omitted.
        task_name (str): Task stored on the block. An empty name skips the
            task-free limit, because there is no task to drop.
        abbreviations (dict[str, str] | None): Study-specific expansions.
        max_variants (int): Maximum number of paraphrases to append.

    Returns:
        tuple[list[str], ParaphraseFilterCounts]: Original sentence first, then
        accepted paraphrases, plus drop and synonym counts. A variant needs at
        least 2 words and at most the larger of 50 words and twice the original
        length. The list may be shorter than ``max_variants + 1``.
    """
    kept = [original_text]
    word_limit = max(50, 2 * _word_count(original_text))
    kept_tokens = [_tokens(original_text)]
    kept_normalized = {_normalized(original_text)}
    counts = ParaphraseFilterCounts()
    synonym_kept = 0
    task_free_kept = 0
    task_free_allowed = _task_free_allowed(relation)
    for raw_variant in raw_variants:
        if len(kept) >= max_variants + 1:
            break
        parsed = _coerce_variant(raw_variant)
        if parsed is None:
            continue
        variant = " ".join(parsed.text.split())
        if not variant:
            continue
        normalized = _normalized(variant)
        if normalized in kept_normalized:
            continue
        words = _word_count(variant)
        if words < _MIN_VARIANT_WORDS or words > word_limit:
            continue
        tokens = _tokens(variant)
        if any(
            _jaccard(tokens, previous) > _NEAR_DUPLICATE_JACCARD
            for previous in kept_tokens
        ):
            continue
        if relation is not None:
            if not _declared_phrases_appear(parsed, variant):
                counts.n_dropped_phrase += 1
                continue
            if declares_hidden_swap(
                relation, parsed.left_phrase, parsed.right_phrase
            ):
                counts.n_dropped_phrase += 1
                continue
            if not generic_phrase_keeps_word(relation.left, parsed.left_phrase):
                counts.n_dropped_phrase += 1
                continue
            if not generic_phrase_keeps_word(relation.right, parsed.right_phrase):
                counts.n_dropped_phrase += 1
                continue
            kept_relation, _reason = paraphrase_keeps_relation(
                variant,
                original_text,
                relation,
                abbreviations=abbreviations,
                left_phrase=parsed.left_phrase or None,
                right_phrase=parsed.right_phrase or None,
            )
            if not kept_relation:
                counts.n_dropped_relation += 1
                continue
        is_synonym = _variant_uses_synonym(
            parsed, relation, task_name, abbreviations
        )
        if is_synonym and synonym_kept >= _MAX_SYNONYM_VARIANTS:
            counts.n_dropped_phrase += 1
            continue
        task_free = bool(task_name.strip()) and not parsed.task_phrase.strip()
        if task_free and (
            not task_free_allowed or task_free_kept >= _MAX_TASK_FREE_VARIANTS
        ):
            counts.n_dropped_phrase += 1
            continue
        kept.append(variant)
        kept_tokens.append(tokens)
        kept_normalized.add(normalized)
        if is_synonym:
            synonym_kept += 1
            counts.n_synonym_variants += 1
        if task_free:
            task_free_kept += 1
    return kept, counts


def _coerce_variant(raw_variant: ParaphraseVariant | str | dict) -> ParaphraseVariant | None:
    if isinstance(raw_variant, ParaphraseVariant):
        return raw_variant
    if isinstance(raw_variant, str):
        return ParaphraseVariant(text=raw_variant)
    if isinstance(raw_variant, dict):
        try:
            return ParaphraseVariant.model_validate(raw_variant)
        except ValidationError:
            return None



def _declared_phrases_appear(parsed: ParaphraseVariant, variant: str) -> bool:
    folded = variant.lower()
    for phrase in (parsed.left_phrase, parsed.right_phrase, parsed.task_phrase):
        cleaned = " ".join(phrase.split())
        if cleaned and cleaned.lower() not in folded:
            return False
    return True


def _variant_uses_synonym(
    parsed: ParaphraseVariant,
    relation: BlockRelation | None,
    task_name: str,
    abbreviations: dict[str, str] | None,
) -> bool:
    if relation is None:
        return False
    pairs = (
        (parsed.left_phrase, relation.left),
        (parsed.right_phrase, relation.right),
        (parsed.task_phrase, task_name),
    )
    if relation.relation_kind == RelationKind.MAIN_EFFECT:
        pairs = (
            (parsed.left_phrase, relation.factor),
            (parsed.task_phrase, task_name),
        )
    elif relation.relation_kind == RelationKind.ASSOCIATION:
        covariate = " ".join(relation.covariates)
        pairs = (
            (parsed.left_phrase, covariate),
            (parsed.task_phrase, task_name),
        )
    return any(
        phrase_is_synonym(phrase, original, abbreviations)
        for phrase, original in pairs
    )


def _task_free_allowed(relation: BlockRelation | None) -> bool:
    if relation is None:
        return True
    if relation.relation_kind in {
        RelationKind.MAIN_EFFECT,
        RelationKind.ASSOCIATION,
        RelationKind.UNSPECIFIED,
    }:
        return False
    if side_is_generic(relation.left) or side_is_generic(relation.right):
        return False
    return True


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
    client: JSONClient,
    original_text: str,
    relation: BlockRelation,
    usage_meter: UsageMeter,
) -> list[dict]:
    user_prompt = json.dumps(
        {"text": original_text, "relation": relation.model_dump(mode="json")},
        ensure_ascii=False,
    )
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
    coerced: list[dict] = []
    for item in data.get("variants") or []:
        if isinstance(item, dict):
            coerced.append(item)
        elif isinstance(item, str):
            coerced.append({"text": item})
    return coerced


def _paraphrase_paper(
    pmid: int,
    paper_rows: list[dict],
    *,
    cache_path: Path,
    fingerprint: str,
    client: JSONClient,
    usage_meter: UsageMeter,
    force: bool,
) -> tuple[list[dict], int, int, ParaphraseFilterCounts]:
    cached = None if force else _load_paper_cache(cache_path, fingerprint)
    stored = dict(cached.blocks) if cached is not None else {}
    if force:
        existing = _load_paper_cache(cache_path, fingerprint)
        stored_for_save = dict(existing.blocks) if existing is not None else {}
    else:
        stored_for_save = dict(stored)
    hits = 0
    generated = 0
    filter_counts = ParaphraseFilterCounts()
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
            relation = build_block_relation(
                row.get("block_labels"), row.get("caption")
            )
            structured = row.get("text_structured") or {}
            task_name = ""
            if isinstance(structured, dict):
                task_name = str(structured.get("task") or "")
            raw_variants = _request_paraphrases(
                client, text, relation, usage_meter
            )
            variants, block_counts = filter_paraphrase_variants(
                text,
                raw_variants,
                relation=relation,
                task_name=task_name,
            )
            filter_counts.n_dropped_relation += block_counts.n_dropped_relation
            filter_counts.n_dropped_phrase += block_counts.n_dropped_phrase
            filter_counts.n_synonym_variants += block_counts.n_synonym_variants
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
    return updated_rows, hits, generated, filter_counts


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
    ) -> tuple[int, list[tuple[int, dict]], int, int, ParaphraseFilterCounts, UsageMeter]:
        worker_meter = UsageMeter()
        client = factory()
        updated_rows, hits, generated, filter_counts = _paraphrase_paper(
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
        return pmid, paired, hits, generated, filter_counts, worker_meter

    results: list[dict | None] = [None] * len(rows)
    total_hits = 0
    total_generated = 0
    total_counts = ParaphraseFilterCounts()
    workers = max(1, int(max_workers))
    try:
        if workers == 1:
            for pmid, indexed_rows in papers:
                _pmid, paired, hits, generated, filter_counts, worker_meter = job(
                    pmid, indexed_rows
                )
                total_hits += hits
                total_generated += generated
                _add_filter_counts(total_counts, filter_counts)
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
                    _pmid, paired, hits, generated, filter_counts, worker_meter = (
                        future.result()
                    )
                    total_hits += hits
                    total_generated += generated
                    _add_filter_counts(total_counts, filter_counts)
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
        n_variants_dropped_relation=total_counts.n_dropped_relation,
        n_variants_dropped_phrase=total_counts.n_dropped_phrase,
        n_synonym_variants=total_counts.n_synonym_variants,
    )
    return ordered, stats


def _add_filter_counts(
    target: ParaphraseFilterCounts, source: ParaphraseFilterCounts
) -> None:
    target.n_dropped_relation += source.n_dropped_relation
    target.n_dropped_phrase += source.n_dropped_phrase
    target.n_synonym_variants += source.n_synonym_variants


def _absorb_usage(target: UsageMeter, source: UsageMeter) -> None:
    for job_name, usage in source.by_job.items():
        target.add(usage, job=job_name)
