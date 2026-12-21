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
from src.schemas import (
    BlockRelation,
    ParaphraseCandidate,
    ParaphraseCheck,
    ParaphraseLLMResponse,
    ParaphraseVariant,
)
from src.text.relation import (
    RelationKind,
    _content_tokens,
    build_block_relation,
    declares_hidden_swap,
    generic_phrase_keeps_word,
    paraphrase_keeps_relation,
    phrase_is_synonym,
    share_label_tail,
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
- Up to 2 variants may omit the task name when the condition words already
  make the task clear (story vs math, faces vs shapes, move tongue).
- Keep the task when a bare side could mean something else: high vs low,
  TP1 vs TP2, patients vs controls, task vs rest.

# Styles
Write the full-sentence variants first, then 2 or 3 short queries of 2 to 6 words.
Short queries look like: "Move tongue", "Face image vs place image",
"2-back vs 0-back", "Story minus math", "Math lower than story".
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
_MIN_VARIANT_WORDS = 2
_BARE_MODIFIERS = {
    "high",
    "low",
    "positive",
    "negative",
    "correct",
    "incorrect",
    "easy",
    "hard",
    "early",
    "late",
    "pre",
    "post",
    "first",
    "second",
}
_GROUP_WORDS = {"patients", "controls", "session", "group"}
_CODE_TOKEN = re.compile(r"^[a-z]{0,3}\d+$")
_PHRASE_CHECKS = {
    ParaphraseCheck.PHRASE_NOT_COPIED,
    ParaphraseCheck.HIDDEN_SWAP,
    ParaphraseCheck.GENERIC_RENAMED,
    ParaphraseCheck.SYNONYM_CAP,
    ParaphraseCheck.TASK_REQUIRED,
}
_RELATION_CHECKS = {
    ParaphraseCheck.SIDE_NOT_FOUND,
    ParaphraseCheck.DIRECTION_DROPPED,
    ParaphraseCheck.DIRECTION_FLIPPED,
    ParaphraseCheck.VS_GAINED_DIRECTION,
    ParaphraseCheck.COMPARE_WORD_MISSING,
    ParaphraseCheck.ADDED_RELATION,
    ParaphraseCheck.ASSOCIATION_SIGN,
    ParaphraseCheck.MAIN_EFFECT,
    ParaphraseCheck.ASSOCIATION,
    ParaphraseCheck.CONNECTIVITY,
    ParaphraseCheck.SEED,
}

_TOKEN = re.compile(r"[a-z0-9]+")
_NEAR_DUPLICATE_JACCARD = 0.85


class CachedBlockParaphrase(BaseModel):
    source_text_hash: str
    variants: list[str] = Field(default_factory=list)
    candidates: list[ParaphraseCandidate] = Field(default_factory=list)
    relation: dict = Field(default_factory=dict)
    task_name: str = ""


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
    check_counts: dict[str, int] = Field(default_factory=dict)


class ParaphraseFilterCounts(BaseModel):
    """How many candidates the paraphrase filter dropped or kept as synonyms."""

    n_dropped_relation: int = 0
    n_dropped_phrase: int = 0
    n_synonym_variants: int = 0
    check_counts: dict[str, int] = Field(default_factory=dict)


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


def task_word_required(relation: BlockRelation | None) -> bool:
    """Decide whether a paraphrase must name the task.

    Args:
        relation (BlockRelation | None): Contrast the sentence describes.

    Returns:
        bool: True when a bare side could mean a different task, or when an
        unspecified block would otherwise lose its only context.
    """
    if relation is None:
        return False
    if relation.relation_kind == RelationKind.UNSPECIFIED:
        return True
    if relation.relation_kind == RelationKind.MAIN_EFFECT:
        return _label_needs_task(relation.factor)
    if relation.relation_kind == RelationKind.ASSOCIATION:
        return _label_needs_task(" ".join(relation.covariates))
    return _label_needs_task(relation.left) or _label_needs_task(relation.right)


def _label_needs_task(label: str) -> bool:
    tokens = _content_tokens(label)
    if not tokens:
        return False
    return all(_token_needs_task(token) for token in tokens)


def _token_needs_task(token: str) -> bool:
    if token in _BARE_MODIFIERS or token in _GROUP_WORDS:
        return True
    if token in {"task", "rest", "baseline", "control", "fixation", "null"}:
        return True
    if len(token) == 1:
        return True
    return _CODE_TOKEN.match(token) is not None


def tag_paraphrase_candidates(
    original_text: str,
    raw_variants: list[ParaphraseVariant | str | dict],
    *,
    relation: BlockRelation | None = None,
    task_name: str = "",
    abbreviations: dict[str, str] | None = None,
) -> list[ParaphraseCandidate]:
    """Tag every candidate instead of deleting the ones that fail a check.

    Args:
        original_text (str): Sentence that training already uses.
        raw_variants (list[ParaphraseVariant | str | dict]): Candidates from one call.
        relation (BlockRelation | None): Question the paraphrases must keep.
        task_name (str): Task stored on the block.
        abbreviations (dict[str, str] | None): Study-specific expansions.

    Returns:
        list[ParaphraseCandidate]: One entry per non-empty candidate, in order.
        ``check`` is the first failure, or ``ok``.
    """
    word_limit = max(50, 2 * _word_count(original_text))
    kept_tokens = [_tokens(original_text)]
    kept_normalized = {_normalized(original_text)}
    synonym_kept = 0
    checked_relation = share_label_tail(relation) if relation is not None else None
    tagged: list[ParaphraseCandidate] = []
    for raw_variant in raw_variants:
        parsed = _coerce_variant(raw_variant)
        if parsed is None:
            continue
        variant = " ".join(parsed.text.split())
        if not variant:
            continue
        check = _first_failed_check(
            original_text,
            parsed,
            variant,
            relation=relation,
            checked_relation=checked_relation,
            task_name=task_name,
            abbreviations=abbreviations,
            word_limit=word_limit,
            kept_tokens=kept_tokens,
            kept_normalized=kept_normalized,
            synonym_kept=synonym_kept,
        )
        if check == ParaphraseCheck.OK:
            kept_tokens.append(_tokens(variant))
            kept_normalized.add(_normalized(variant))
            if _variant_uses_synonym(parsed, relation, task_name, abbreviations):
                synonym_kept += 1
        tagged.append(
            ParaphraseCandidate(
                text=variant,
                left_phrase=parsed.left_phrase,
                right_phrase=parsed.right_phrase,
                task_phrase=parsed.task_phrase,
                check=check,
            )
        )
    return tagged


def _first_failed_check(
    original_text: str,
    parsed: ParaphraseVariant,
    variant: str,
    *,
    relation: BlockRelation | None,
    checked_relation: BlockRelation | None,
    task_name: str,
    abbreviations: dict[str, str] | None,
    word_limit: int,
    kept_tokens: list[set[str]],
    kept_normalized: set[str],
    synonym_kept: int,
) -> ParaphraseCheck:
    normalized = _normalized(variant)
    if normalized in kept_normalized:
        return ParaphraseCheck.DUPLICATE
    words = _word_count(variant)
    if words < _MIN_VARIANT_WORDS:
        return ParaphraseCheck.TOO_SHORT
    if words > word_limit:
        return ParaphraseCheck.TOO_LONG
    tokens = _tokens(variant)
    if any(_jaccard(tokens, previous) > _NEAR_DUPLICATE_JACCARD for previous in kept_tokens):
        return ParaphraseCheck.NEAR_DUPLICATE
    if relation is not None and checked_relation is not None:
        if not _declared_phrases_appear(parsed, variant):
            return ParaphraseCheck.PHRASE_NOT_COPIED
        if declares_hidden_swap(
            checked_relation, parsed.left_phrase, parsed.right_phrase
        ):
            return ParaphraseCheck.HIDDEN_SWAP
        if not generic_phrase_keeps_word(relation.left, parsed.left_phrase):
            return ParaphraseCheck.GENERIC_RENAMED
        if not generic_phrase_keeps_word(relation.right, parsed.right_phrase):
            return ParaphraseCheck.GENERIC_RENAMED
        kept_relation, reason = paraphrase_keeps_relation(
            variant,
            original_text,
            relation,
            abbreviations=abbreviations,
            left_phrase=parsed.left_phrase or None,
            right_phrase=parsed.right_phrase or None,
        )
        if not kept_relation:
            return _check_for_reason(reason)
    if _variant_uses_synonym(parsed, relation, task_name, abbreviations):
        if synonym_kept >= _MAX_SYNONYM_VARIANTS:
            return ParaphraseCheck.SYNONYM_CAP
    task_free = bool(task_name.strip()) and not parsed.task_phrase.strip()
    if task_free and task_word_required(relation):
        return ParaphraseCheck.TASK_REQUIRED
    return ParaphraseCheck.OK


def _check_for_reason(reason: str) -> ParaphraseCheck:
    return {
        "side_not_found": ParaphraseCheck.SIDE_NOT_FOUND,
        "direction_dropped": ParaphraseCheck.DIRECTION_DROPPED,
        "direction_flipped": ParaphraseCheck.DIRECTION_FLIPPED,
        "vs_gained_direction": ParaphraseCheck.VS_GAINED_DIRECTION,
        "compare_word_missing": ParaphraseCheck.COMPARE_WORD_MISSING,
        "added_relation": ParaphraseCheck.ADDED_RELATION,
        "association_sign": ParaphraseCheck.ASSOCIATION_SIGN,
        "main_effect": ParaphraseCheck.MAIN_EFFECT,
        "association": ParaphraseCheck.ASSOCIATION,
        "connectivity": ParaphraseCheck.CONNECTIVITY,
        "seed": ParaphraseCheck.SEED,
    }.get(reason, ParaphraseCheck.DIRECTION_DROPPED)


def accepted_variants(
    original_text: str,
    candidates: list[ParaphraseCandidate],
    max_variants: int = 10,
) -> list[str]:
    """Return the original sentence plus candidates tagged ``ok``.

    Args:
        original_text (str): Sentence training already uses.
        candidates (list[ParaphraseCandidate]): Tagged paraphrases.
        max_variants (int): Maximum number of paraphrases to append.

    Returns:
        list[str]: Original sentence first.
    """
    kept = [original_text]
    for candidate in candidates:
        if len(kept) >= max_variants + 1:
            break
        if candidate.check == ParaphraseCheck.OK:
            kept.append(candidate.text)
    return kept


def _counts_from_candidates(
    candidates: list[ParaphraseCandidate],
) -> ParaphraseFilterCounts:
    counts = ParaphraseFilterCounts()
    for candidate in candidates:
        counts.check_counts[candidate.check.value] = (
            counts.check_counts.get(candidate.check.value, 0) + 1
        )
        if candidate.check in _PHRASE_CHECKS:
            counts.n_dropped_phrase += 1
        elif candidate.check in _RELATION_CHECKS:
            counts.n_dropped_relation += 1
    return counts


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
        task_name (str): Task stored on the block.
        abbreviations (dict[str, str] | None): Study-specific expansions.
        max_variants (int): Maximum number of paraphrases to append.

    Returns:
        tuple[list[str], ParaphraseFilterCounts]: Original sentence first, then
        accepted paraphrases, plus drop and synonym counts.
    """
    candidates = tag_paraphrase_candidates(
        original_text,
        raw_variants,
        relation=relation,
        task_name=task_name,
        abbreviations=abbreviations,
    )
    counts = _counts_from_candidates(candidates)
    counts.n_synonym_variants = _accepted_synonym_count(
        candidates, relation, task_name, abbreviations, max_variants
    )
    return accepted_variants(original_text, candidates, max_variants), counts


def _accepted_synonym_count(
    candidates: list[ParaphraseCandidate],
    relation: BlockRelation | None,
    task_name: str,
    abbreviations: dict[str, str] | None,
    max_variants: int,
) -> int:
    kept = 0
    synonyms = 0
    for candidate in candidates:
        if candidate.check != ParaphraseCheck.OK:
            continue
        if kept >= max_variants:
            break
        kept += 1
        parsed = ParaphraseVariant(
            text=candidate.text,
            left_phrase=candidate.left_phrase,
            right_phrase=candidate.right_phrase,
            task_phrase=candidate.task_phrase,
        )
        if _variant_uses_synonym(parsed, relation, task_name, abbreviations):
            synonyms += 1
    return synonyms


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
    variant_tokens = _loose_tokens(variant)
    for phrase in (parsed.left_phrase, parsed.right_phrase, parsed.task_phrase):
        phrase_tokens = _loose_tokens(phrase)
        if phrase_tokens and not _tokens_in_order(variant_tokens, phrase_tokens):
            return False
    return True


def _loose_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in re.findall(r"[a-z0-9]+", text.lower().replace("-", " ")):
        if token.endswith("s") and len(token) > 3:
            token = token[:-1]
        tokens.append(token)
    return tokens


def _tokens_in_order(haystack: list[str], needle: list[str]) -> bool:
    if not needle:
        return True
    last = len(haystack) - len(needle)
    for start in range(last + 1):
        if haystack[start : start + len(needle)] == needle:
            return True
    return False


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
        relation = build_block_relation(row.get("block_labels"), row.get("caption"))
        structured = row.get("text_structured") or {}
        task_name = ""
        if isinstance(structured, dict):
            task_name = str(structured.get("task") or "")
        candidates: list[ParaphraseCandidate] = []
        cache_has_candidates = (
            cached_block is not None and bool(cached_block.candidates)
        )
        if (
            not force
            and cached_block is not None
            and cached_block.source_text_hash == text_hash
            and cache_has_candidates
        ):
            if cached_block.relation:
                relation = BlockRelation.model_validate(cached_block.relation)
            if cached_block.task_name:
                task_name = cached_block.task_name
            candidates = tag_paraphrase_candidates(
                text,
                [candidate.model_dump() for candidate in cached_block.candidates],
                relation=relation,
                task_name=task_name,
            )
            hits += 1
        elif not text.strip():
            candidates = []
        else:
            raw_variants = _request_paraphrases(client, text, relation, usage_meter)
            candidates = tag_paraphrase_candidates(
                text,
                raw_variants,
                relation=relation,
                task_name=task_name,
            )
            generated += 1
        block_counts = _counts_from_candidates(candidates)
        block_counts.n_synonym_variants = _accepted_synonym_count(
            candidates, relation, task_name, None, 10
        )
        _add_filter_counts(filter_counts, block_counts)
        variants = accepted_variants(text, candidates) if text.strip() else [text]
        stored_for_save[key] = CachedBlockParaphrase(
            source_text_hash=text_hash,
            candidates=candidates,
            relation=relation.model_dump(mode="json"),
            task_name=task_name,
        )
        updated = dict(row)
        updated["text_variants"] = variants
        updated["text_variant_candidates"] = [
            candidate.model_dump(mode="json") for candidate in candidates
        ]
        updated_rows.append(updated)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = CachedPaperParaphrase(
        pmid=pmid,
        fingerprint=fingerprint,
        blocks=stored_for_save,
    )
    payload_dict = payload.model_dump(mode="json")
    for block in payload_dict["blocks"].values():
        if block.get("candidates"):
            block.pop("variants", None)
    cache_path.write_text(
        json.dumps(payload_dict, indent=2) + "\n", encoding="utf-8"
    )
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
        check_counts=dict(total_counts.check_counts),
    )
    return ordered, stats


def _add_filter_counts(
    target: ParaphraseFilterCounts, source: ParaphraseFilterCounts
) -> None:
    target.n_dropped_relation += source.n_dropped_relation
    target.n_dropped_phrase += source.n_dropped_phrase
    target.n_synonym_variants += source.n_synonym_variants
    for check_name, count in source.check_counts.items():
        target.check_counts[check_name] = target.check_counts.get(check_name, 0) + count


def _absorb_usage(target: UsageMeter, source: UsageMeter) -> None:
    for job_name, usage in source.by_job.items():
        target.add(usage, job=job_name)
