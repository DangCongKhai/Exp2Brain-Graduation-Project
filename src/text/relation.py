"""Relation records and sentence checks for table rewrites."""

from __future__ import annotations

import hashlib
import re

from src.schemas import BlockLabels, BlockRelation, MapKind, RelationKind
from src.tables.coords import normalize_text
from src.tables.label_patterns import spaced_condition_contrast, strip_stats_clauses

_CONTRAST = re.compile(
    r"(?i)(?P<left>[A-Za-z0-9][^<>]{0,80}?)\s*"
    r"(?P<op>>|<|≥|≤|>=|<=|vs\.?|versus|\bminus\b|"
    r"compared\s+to|compared\s+with)\s*"
    r"(?P<right>[A-Za-z0-9][^<>]{0,40})"
)
_MAIN_EFFECT = re.compile(r"(?i)\bmain\s+effects?\s+of\s+(.+)")
_ASSOCIATION = re.compile(
    r"(?i)\b(?:correlat\w*\s+with|associated\s+with)\s+"
    r"(?:higher\s+|lower\s+)?(.+?)\s+scores?\b"
)
_ASSOCIATION_WORD = re.compile(r"(?i)\b(correlat\w*|associated\s+with|covar\w*)\b")
_CONNECTIVITY = re.compile(
    r"(?i)\b(psychophysiological|\bppi\b|connectivity)\b"
)
_SEED = re.compile(
    r"(?i)(?:with|from)\s+(?:the\s+)?([A-Za-z][\w\-]+)\s+(?:cluster|seed)"
)
_ANOVA = re.compile(r"(?i)\b(anova|main\s+effects?\s+of)\b")
_STOP_WORDS = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "for",
    "to",
    "from",
    "with",
    "during",
    "between",
    "and",
    "or",
    "by",
    "showing",
    "greater",
    "activation",
    "regions",
    "brain",
    "effect",
    "main",
    "condition",
    "conditions",
    "task",
    "versus",
    "within",
    "inside",
    "across",
    "among",
}
_HEMISPHERE_TOKENS = {"rh", "lh", "left", "right"}
_GLUED_CONDITION_ENDINGS = ("baseline", "control", "action", "rest", "task")
_TASK_FRAMES = (
    "{clause} in the {task}.",
    "{clause} during the {task}.",
    "{clause} for the {task}.",
    "In the {task}, {clause}.",
)
_CLAUSE_FIRST_FRAMES = _TASK_FRAMES[:3]
_SIDE_STOP_WORDS = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "for",
    "to",
    "from",
    "with",
    "during",
    "and",
    "or",
    "between",
    "than",
}
_GENERIC_SIDE_WORDS = {"task", "rest", "baseline", "control", "fixation", "null"}
_GREATER_WORDS = (
    "greater",
    "higher",
    "more",
    "stronger",
    "increased",
    "exceeded",
    "exceeds",
    "exceed",
    "larger",
    "enhanced",
    "elevated",
    "above",
)
_LESS_WORDS = (
    "lower",
    "less",
    "weaker",
    "decreased",
    "reduced",
    "smaller",
    "diminished",
    "lesser",
    "below",
)
_COMPARE_WORDS = (
    "versus",
    "vs",
    "compared",
    "contrasted",
    "relative to",
    "against",
    "difference between",
)
_DIRECTION_WORDS = set(_GREATER_WORDS + _LESS_WORDS)
# "A exceeded by B" puts the greater side second.
_PASSIVE_GREATER = re.compile(
    r"\b(?:exceeded|surpassed|outperformed|outweighed)\s+by\b", re.I
)
_RELATION_WORD_PATTERNS = tuple(
    rf"\b{word}\b"
    for word in _GREATER_WORDS + _LESS_WORDS + _COMPARE_WORDS + ("minus",)
) + (
    r"\bmain effects?\b",
    r"\bcorrelat\w*\b",
    r"\bassociated\s+with\b",
    r"\bcovar\w*\b",
)
_SIGN_WORDS = ("positive", "negative", "positively", "negatively")


def assigned_task_frame(table_id: str, block_index: int) -> str:
    """Pick one task-frame template for a block inside a table.

    Args:
        table_id (str): Table id. The same table always starts at the same frame.
        block_index (int): Position of the block inside that table.

    Returns:
        str: One ``_TASK_FRAMES`` template.
        Consecutive blocks in one table do not share the same frame.
    """
    digest = int(hashlib.sha256(table_id.encode("utf-8")).hexdigest()[:8], 16)
    slot = digest + max(0, block_index)
    return _TASK_FRAMES[slot % len(_TASK_FRAMES)]


def required_relation_clause(relation: BlockRelation) -> str:
    """Pick one literal fallback clause for a relation.

    Args:
        relation (BlockRelation): Question built from the block label.

    Returns:
        str: One clause from ``_relation_clauses``. Used when the model
        sentence fails fidelity. Call 2 does not paste this clause.
    """
    clauses = _relation_clauses(relation)
    digest = _relation_digest(relation)
    return clauses[(digest // 4) % len(clauses)]


def relation_word_constraints(
    relation: BlockRelation,
) -> tuple[list[list[str]], list[str]]:
    """Soft cue words for Call 2. Not used to fail a sentence.

    Args:
        relation (BlockRelation): Question built from the block label.

    Returns:
        tuple[list[list[str]], list[str]]: ``(must_include, must_not_include)``.
        ``must_not_include`` is always empty. Condition names can contain
        words such as ``less`` or ``higher``, so those are never banned.
        ``must_include`` stays a soft prompt hint only.
    """
    must_include: list[list[str]] = []
    if (
        relation.relation_kind == RelationKind.DIRECTIONAL_CONTRAST
        and relation.operator == "vs"
    ):
        must_include.append(["versus", "vs", "compared"])
    elif relation.relation_kind == RelationKind.MAIN_EFFECT:
        must_include.append(["main effect"])
    elif relation.relation_kind == RelationKind.ASSOCIATION:
        must_include.append(["associated with", "correlat", "covar"])
    if relation.map_kind == MapKind.CONNECTIVITY:
        must_include.append(["connectivity", "PPI", "psychophysiological"])
    return must_include, []


def build_block_relation(
    block_labels: BlockLabels | dict | None,
    caption: str | None,
) -> BlockRelation:
    """Build the statistical question for one block.

    Args:
        block_labels (BlockLabels | dict | None): Parsed outer and inner labels.
        caption (str | None): Table caption. Used when the label has no operator.

    Returns:
        BlockRelation: Direction, association, main effect, or unspecified.
        A label operator wins over the caption.
    """
    outer, inner = _label_parts(block_labels)
    label = _preferred_label(outer, inner)
    caption_text = normalize_text(caption)
    source_label = label or _short_text(caption_text)
    map_kind = (
        MapKind.CONNECTIVITY
        if _CONNECTIVITY.search(f"{label} {caption_text}")
        else MapKind.ACTIVATION
    )
    seed_match = _SEED.search(caption_text)
    seed = seed_match.group(1) if seed_match else ""

    parsed = _parse_contrast(label) if label else None
    if parsed is None and label:
        spaced = spaced_condition_contrast(label)
        if spaced is not None:
            left, right, _alias = spaced
            parsed = (left, "minus", right)
    if parsed is not None:
        left, operator, right = parsed
        return BlockRelation(
            relation_kind=RelationKind.DIRECTIONAL_CONTRAST,
            left=left,
            right=right,
            operator=operator,
            map_kind=map_kind,
            seed=seed,
            source_label=source_label,
        )

    if label and _MAIN_EFFECT.search(label) and _parse_contrast(label) is None:
        return BlockRelation(
            relation_kind=RelationKind.MAIN_EFFECT,
            factor=_main_effect_factor(label),
            map_kind=map_kind,
            seed=seed,
            source_label=source_label,
        )

    association = _ASSOCIATION.search(caption_text) if caption_text else None
    caption_contrast = _parse_contrast(caption_text) if caption_text else None
    if association is not None and caption_contrast is None:
        covariates = _split_covariates(association.group(1))
        return BlockRelation(
            relation_kind=RelationKind.ASSOCIATION,
            covariates=covariates,
            map_kind=map_kind,
            seed=seed,
            source_label=source_label,
        )
    if caption_contrast is not None:
        left, operator, right = caption_contrast
        return BlockRelation(
            relation_kind=RelationKind.DIRECTIONAL_CONTRAST,
            left=left,
            right=right,
            operator=operator,
            map_kind=map_kind,
            seed=seed,
            source_label=source_label,
        )
    if caption_text and _ANOVA.search(caption_text):
        return BlockRelation(
            relation_kind=RelationKind.MAIN_EFFECT,
            factor=_main_effect_factor(caption_text),
            map_kind=map_kind,
            seed=seed,
            source_label=source_label,
        )
    if caption_text:
        spaced = spaced_condition_contrast(caption_text)
        if spaced is not None:
            left, right, _alias = spaced
            return BlockRelation(
                relation_kind=RelationKind.DIRECTIONAL_CONTRAST,
                left=left,
                right=right,
                operator="minus",
                map_kind=map_kind,
                seed=seed,
                source_label=source_label,
            )
    return BlockRelation(
        map_kind=map_kind,
        seed=seed,
        source_label=source_label,
    )


def relation_signature(relation: BlockRelation) -> tuple[str, ...]:
    """Return the fields that make two block questions different."""
    covariates = tuple(name.lower() for name in relation.covariates)
    return (
        relation.relation_kind.value,
        relation.left.lower(),
        relation.right.lower(),
        relation.operator,
        relation.map_kind.value,
        relation.factor.lower(),
        relation.seed.lower(),
        relation.source_label.lower(),
        ",".join(covariates),
    )


def relation_fidelity(
    sentence: str,
    relation: BlockRelation,
    *,
    abbreviations: dict[str, str] | None = None,
    label_text: str = "",
) -> tuple[bool, str]:
    """Check that a rewritten sentence is non-empty.

    Keyword bans and required phrases are not enforced. Condition names such
    as ``less well-learned`` or ``higher impulsivity`` may contain direction
    words without claiming a greater/less contrast.

    Args:
        sentence (str): Rewritten block sentence.
        relation (BlockRelation): Unused. Kept for call sites.
        abbreviations (dict[str, str] | None): Unused. Kept for call sites.
        label_text (str): Unused. Kept for call sites.

    Returns:
        tuple[bool, str]: ``(ok, reason)``. Only an empty sentence fails.
    """
    del relation, abbreviations, label_text
    text = normalize_text(sentence)
    if not text:
        return False, "empty"
    return True, "ok"


def literal_relation_sentence(task: str, relation: BlockRelation) -> str:
    """Render a relation record without asking the model again.

    Args:
        task (str): Paradigm name from Call 1.
        relation (BlockRelation): Question to render.

    Returns:
        str: One sentence that keeps the operator or the question type.
        The task phrase opens the sentence or closes it. The same relation
        always picks the same wording.
    """
    task_text = normalize_text(task) or "The experiment"
    digest = _relation_digest(relation)
    clause = required_relation_clause(relation)
    if task_text == "The experiment":
        task_last = ((digest // 16) % 2) == 1
        if task_last:
            return f"{_capitalize_clause(clause)} in the experiment."
        return f"In the experiment, {clause}."
    templates = _TASK_FRAMES
    if _task_contains_side(task_text, relation):
        templates = _CLAUSE_FIRST_FRAMES
    template = templates[digest % len(templates)]
    clause_text = (
        _capitalize_clause(clause) if template.startswith("{clause}") else clause
    )
    return template.format(task=task_text, clause=clause_text)


def _label_parts(block_labels: BlockLabels | dict | None) -> tuple[str, str]:
    if block_labels is None:
        return "", ""
    if isinstance(block_labels, BlockLabels):
        return block_labels.outer or "", block_labels.inner or ""
    return (
        str(block_labels.get("outer") or ""),
        str(block_labels.get("inner") or ""),
    )


def _preferred_label(outer: str, inner: str) -> str:
    outer_text = normalize_text(outer)
    inner_text = normalize_text(inner)
    if inner_text and (_parse_contrast(inner_text) or spaced_condition_contrast(inner_text)):
        return inner_text
    if outer_text and (_parse_contrast(outer_text) or spaced_condition_contrast(outer_text)):
        return outer_text
    return inner_text or outer_text


def _side_has_letters(name: str) -> bool:
    return bool(name) and bool(re.search(r"[A-Za-z]", name))


def _parse_contrast(text: str) -> tuple[str, str, str] | None:
    """Pick the contrast operator whose two sides name conditions.

    Args:
        text (str): Label or caption fragment, which may end in a p-value.

    Returns:
        tuple[str, str, str] | None: ``(left, operator, right)``. A trailing
        ``p < 0.05`` is ignored so it cannot replace the real contrast.
    """
    if not text:
        return None
    cleaned = strip_stats_clauses(text)
    for candidate in reversed(list(_CONTRAST.finditer(cleaned))):
        left = _condition_name(candidate.group("left"), from_end=True)
        right = _condition_name(candidate.group("right"), from_end=False)
        if _side_has_letters(left) and _side_has_letters(right):
            return left, _normalize_operator(candidate.group("op")), right
    return None


def _normalize_operator(raw: str) -> str:
    token = raw.lower().strip()
    if token in {">", ">=", "≥"}:
        return ">"
    if token in {"<", "<=", "≤"}:
        return "<"
    if token == "minus":
        return "minus"
    return "vs"


def _condition_name(side: str, *, from_end: bool) -> str:
    side = re.sub(r"\([^)]*\)", " ", side)
    side = side.split(",")[0]
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-]*", side)
    expanded: list[str] = []
    for word in words:
        expanded.extend(_split_glued_condition_token(word))
    if from_end:
        expanded = list(reversed(expanded))
    kept: list[str] = []
    for word in expanded:
        if word.lower() in _STOP_WORDS:
            if kept:
                break
            continue
        kept.append(word)
        if len(kept) == 4:
            break
    if from_end:
        kept.reverse()
    return " ".join(_drop_edge_hemisphere(kept))


def _split_glued_condition_token(word: str) -> list[str]:
    """Split a lowercase token glued onto a condition name.

    Args:
        word (str): One token from a contrast side.

    Returns:
        list[str]: ``effect`` and ``action`` for ``effectaction``. A mixed-case
        token is left whole.
    """
    if not word.islower():
        return [word]
    for ending in _GLUED_CONDITION_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return [word[: -len(ending)], word[-len(ending) :]]
    return [word]


def _drop_edge_hemisphere(words: list[str]) -> list[str]:
    """Drop a leading or trailing hemisphere token when a condition remains."""
    cleaned = list(words)
    if len(cleaned) >= 2 and cleaned[-1].lower() in _HEMISPHERE_TOKENS:
        cleaned.pop()
    if len(cleaned) >= 2 and cleaned[0].lower() in _HEMISPHERE_TOKENS:
        cleaned.pop(0)
    return cleaned


def _main_effect_factor(text: str) -> str:
    cleaned = strip_stats_clauses(text)
    without_parens = re.sub(r"\([^)]*\)", " ", cleaned)
    match = _MAIN_EFFECT.search(without_parens)
    if match is None:
        return "the experimental factors"
    factor = re.split(r"[.;]", match.group(1))[0]
    factor = re.sub(r"(?i)\s*controlling\s+for\s+.*$", "", factor)
    factor = factor.replace(",", " ")
    factor = re.sub(r"\s+", " ", factor).strip(" ,")
    return factor or "the experimental factors"


def _split_covariates(phrase: str) -> list[str]:
    parts = re.split(r"(?i)\s+and\s+|\s*,\s*", phrase)
    names = [re.sub(r"\s+", " ", part).strip(" .") for part in parts]
    return [name for name in names if name]


def _short_text(text: str) -> str:
    words = text.split()[:12]
    return " ".join(words).strip(" .")


def fidelity_missing_fragment(
    sentence: str,
    relation: BlockRelation,
    *,
    abbreviations: dict[str, str] | None = None,
    label_text: str = "",
) -> str:
    """Name why a sentence failed fidelity.

    Args:
        sentence (str): Rewritten block sentence.
        relation (BlockRelation): Unused. Kept for call sites.
        abbreviations (dict[str, str] | None): Unused. Kept for call sites.
        label_text (str): Unused. Kept for call sites.

    Returns:
        str: ``empty`` when the sentence is blank, otherwise empty string.
    """
    ok, reason = relation_fidelity(
        sentence,
        relation,
        abbreviations=abbreviations,
        label_text=label_text,
    )
    if ok:
        return ""
    return reason or "text"


def relation_preserved(
    sentence: str,
    relation: BlockRelation,
    *,
    abbreviations: dict[str, str] | None = None,
    left_phrase: str | None = None,
    right_phrase: str | None = None,
) -> tuple[bool, str]:
    """Check that a sentence still states the block's relation.

    Direction words that sit inside a condition name, such as ``less`` in
    ``less well-learned``, are ignored. ``left_phrase`` and ``right_phrase``
    replace the record's own labels when a paraphrase renamed a side.

    Args:
        sentence (str): Candidate sentence.
        relation (BlockRelation): Question the sentence must keep.
        abbreviations (dict[str, str] | None): Study-specific expansions.
        left_phrase (str | None): Words the sentence uses for the left side.
        right_phrase (str | None): Words the sentence uses for the right side.

    Returns:
        tuple[bool, str]: ``(ok, reason)``. ``reason`` is ``ok`` or a short
        failure name such as ``direction`` or ``seed``.
    """
    text = normalize_text(sentence)
    if relation.relation_kind != RelationKind.UNSPECIFIED and not text:
        return False, "empty"
    if relation.map_kind == MapKind.CONNECTIVITY:
        if not _CONNECTIVITY.search(text):
            return False, "connectivity"
        seed_tokens = _content_tokens(relation.seed)
        if seed_tokens and not _any_token_present(text, seed_tokens):
            return False, "seed"
    if relation.relation_kind == RelationKind.UNSPECIFIED:
        return True, "ok"
    if relation.relation_kind == RelationKind.MAIN_EFFECT:
        if not re.search(r"\bmain effects?\b", text, re.I):
            return False, "main_effect"
        factor_tokens = _content_tokens(relation.factor)
        if factor_tokens and not _any_token_present(text, factor_tokens):
            return False, "main_effect"
        return True, "ok"
    if relation.relation_kind == RelationKind.ASSOCIATION:
        if not _ASSOCIATION_WORD.search(text):
            return False, "association"
        return True, "ok"
    left_label = left_phrase or relation.left
    right_label = right_phrase or relation.right
    side_abbreviations = None if (left_phrase or right_phrase) else abbreviations
    left_tokens = _label_tokens(left_label, side_abbreviations)
    right_tokens = _label_tokens(right_label, side_abbreviations)
    words = _word_list(text)
    left_index = _side_index(words, left_tokens, right_tokens)
    right_index = _side_index(words, right_tokens, left_tokens)
    if left_index is None or right_index is None:
        return False, "side_not_found"
    blanked = _blank_side_words(text, left_tokens, right_tokens)
    greater = _has_word(blanked, _GREATER_WORDS)
    lesser = _has_word(blanked, _LESS_WORDS)
    if _PASSIVE_GREATER.search(blanked):
        greater, lesser = False, True
    minus = _has_word(blanked, ("minus",))
    compared = _has_word(blanked, _COMPARE_WORDS)
    left_first = left_index < right_index
    right_first = right_index < left_index
    greater_form = (greater and left_first) or (lesser and right_first) or (
        minus and left_first
    )
    lesser_form = (greater and right_first) or (lesser and left_first) or (
        minus and right_first
    )
    if relation.operator == ">":
        if greater_form:
            return True, "ok"
        if lesser_form:
            return False, "direction_flipped"
        return False, "direction_dropped"
    if relation.operator == "<":
        if lesser_form:
            return True, "ok"
        if greater_form:
            return False, "direction_flipped"
        return False, "direction_dropped"
    if relation.operator == "vs":
        if greater or lesser:
            return False, "vs_gained_direction"
        if not compared:
            return False, "compare_word_missing"
        return True, "ok"
    if relation.operator == "minus":
        if (minus and left_first) or (greater and left_first):
            return True, "ok"
        if lesser_form or (minus and right_first):
            return False, "direction_flipped"
        return False, "compare_word_missing"
    return True, "ok"


def paraphrase_keeps_relation(
    variant: str,
    original_text: str,
    relation: BlockRelation,
    *,
    abbreviations: dict[str, str] | None = None,
    left_phrase: str | None = None,
    right_phrase: str | None = None,
) -> tuple[bool, str]:
    """Check a paraphrase against the relation and the original sentence.

    An unspecified block may not grow a direction, a main effect, or an
    association that the original sentence did not already state. An
    association may not gain a positive or negative sign.

    Args:
        variant (str): Paraphrase candidate.
        original_text (str): Sentence the paraphrase came from.
        relation (BlockRelation): Question both sentences describe.
        abbreviations (dict[str, str] | None): Study-specific expansions.
        left_phrase (str | None): Words the variant uses for the left side.
        right_phrase (str | None): Words the variant uses for the right side.

    Returns:
        tuple[bool, str]: ``(ok, reason)`` from ``relation_preserved``, or
        ``added_relation`` / ``association_sign`` when the variant adds a claim.
    """
    kept, reason = relation_preserved(
        variant,
        relation,
        abbreviations=abbreviations,
        left_phrase=left_phrase,
        right_phrase=right_phrase,
    )
    if not kept:
        return kept, reason
    if relation.relation_kind == RelationKind.UNSPECIFIED:
        if _relation_word_hits(variant) - _relation_word_hits(original_text):
            return False, "added_relation"
    if relation.relation_kind == RelationKind.ASSOCIATION:
        for word in _SIGN_WORDS:
            if _has_word(variant, (word,)) and not _has_word(original_text, (word,)):
                return False, "association_sign"
    return True, "ok"


def phrase_is_synonym(
    phrase: str,
    original_label: str,
    abbreviations: dict[str, str] | None = None,
) -> bool:
    """True when a declared phrase shares no content token with the original name.

    Args:
        phrase (str): Words the paraphrase used for this part.
        original_label (str): Condition, factor, covariate, or task name.
        abbreviations (dict[str, str] | None): Expansions that still count as the name.

    Returns:
        bool: True for a real renaming such as ``story`` to ``narrative``.
        An empty phrase is not a synonym.
    """
    if not original_label.strip():
        return False
    phrase_tokens = set(_content_tokens(phrase))
    original_tokens = set(_label_tokens(original_label, abbreviations))
    if not phrase_tokens:
        return False
    return phrase_tokens.isdisjoint(original_tokens)


def declares_hidden_swap(
    relation: BlockRelation,
    left_phrase: str,
    right_phrase: str,
) -> bool:
    """True when a declared side uses a token that belongs only to the other side.

    Args:
        relation (BlockRelation): Original contrast.
        left_phrase (str): Words declared as the left side.
        right_phrase (str): Words declared as the right side.

    Returns:
        bool: True for ``left_phrase="passive choice"`` when the record is
        ``active choice > passive choice``.
    """
    original_left = set(_content_tokens(relation.left))
    original_right = set(_content_tokens(relation.right))
    only_left = original_left - original_right
    only_right = original_right - original_left
    left_tokens = set(_content_tokens(left_phrase))
    right_tokens = set(_content_tokens(right_phrase))
    if left_tokens & only_right:
        return True
    if right_tokens & only_left:
        return True
    return False


def generic_phrase_keeps_word(label: str, phrase: str) -> bool:
    """True when a generic side still uses its original word.

    Args:
        label (str): Original condition name.
        phrase (str): Declared phrase. An empty phrase is not a rename.

    Returns:
        bool: False when ``rest`` is rewritten as ``baseline``.
    """
    if not phrase.strip() or not side_is_generic(label):
        return True
    phrase_tokens = set(_content_tokens(phrase))
    return any(token in phrase_tokens for token in _content_tokens(label))


def share_label_tail(relation: BlockRelation) -> BlockRelation:
    """Copy a shared condition tail onto a one-word contrast side.

    Args:
        relation (BlockRelation): Contrast built from raw table labels.

    Returns:
        BlockRelation: The same relation, or one whose short side includes the
        longer side's trailing words. ``High`` versus ``low pain anticipation``
        becomes ``High pain anticipation``.
    """
    left_tokens = _content_tokens(relation.left)
    right_tokens = _content_tokens(relation.right)
    if (
        len(left_tokens) == 1
        and len(right_tokens) >= 2
        and not (set(left_tokens) & set(right_tokens))
        and not side_is_generic(relation.left)
    ):
        tail = " ".join(right_tokens[1:])
        return relation.model_copy(update={"left": f"{relation.left} {tail}".strip()})
    if (
        len(right_tokens) == 1
        and len(left_tokens) >= 2
        and not (set(left_tokens) & set(right_tokens))
        and not side_is_generic(relation.right)
    ):
        tail = " ".join(left_tokens[1:])
        return relation.model_copy(update={"right": f"{relation.right} {tail}".strip()})
    return relation


def side_is_generic(label: str) -> bool:
    """True when every content token of a condition is a generic baseline word.

    Args:
        label (str): One contrast side.

    Returns:
        bool: True for labels such as ``rest`` or ``task``.
    """
    tokens = _content_tokens(label)
    if not tokens:
        return False
    return all(token in _GENERIC_SIDE_WORDS for token in tokens)


def _relation_clauses(relation: BlockRelation) -> list[str]:
    noun = _measured_noun(relation)
    left = relation.left
    right = relation.right
    if relation.relation_kind == RelationKind.MAIN_EFFECT:
        factor = relation.factor or "the experimental factor"
        if relation.map_kind == MapKind.CONNECTIVITY:
            return [f"{noun} showed a main effect of {factor}"]
        return [f"there was a main effect of {factor}"]
    if relation.relation_kind == RelationKind.ASSOCIATION:
        names = " and ".join(relation.covariates) or "the reported measures"
        return [f"{noun} was associated with {names}"]
    if left and right and relation.operator == ">":
        return [
            f"{noun} was greater for {left} than for {right}",
            f"{left} showed greater {noun} than {right}",
            f"{noun} was higher for {left} than for {right}",
        ]
    if left and right and relation.operator == "<":
        return [
            f"{noun} was less for {left} than for {right}",
            f"{noun} was lower for {left} than for {right}",
        ]
    if left and right and relation.operator == "vs":
        if relation.map_kind == MapKind.CONNECTIVITY:
            return [
                f"{noun} was compared between {left} and {right}",
                f"the comparison of {noun} was {left} versus {right}",
            ]
        return [
            f"{noun} was compared between {left} and {right}",
            f"the comparison was {left} versus {right}",
        ]
    if left and right and relation.operator == "minus":
        if relation.map_kind == MapKind.CONNECTIVITY:
            return [f"{noun} was {left} minus {right}"]
        return [f"the map was {left} minus {right}"]
    if relation.source_label:
        return [relation.source_label]
    return ["the reported contrast"]


def _measured_noun(relation: BlockRelation) -> str:
    if relation.map_kind != MapKind.CONNECTIVITY:
        return "activation"
    seed = relation.seed or "unknown seed"
    if seed.lower().startswith("the "):
        return f"connectivity with {seed}"
    return f"connectivity with the {seed}"


def _relation_digest(relation: BlockRelation) -> int:
    payload = "|".join(
        [
            relation.relation_kind.value,
            relation.left,
            relation.operator,
            relation.right,
            relation.map_kind.value,
            relation.seed,
            relation.factor,
            ",".join(relation.covariates),
        ]
    )
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16)


def _task_contains_side(task: str, relation: BlockRelation) -> bool:
    lowered = task.lower()
    for side in (relation.left, relation.right):
        if side and side.lower() in lowered:
            return True
    return False


def _capitalize_clause(clause: str) -> str:
    if not clause:
        return clause
    return clause[0].upper() + clause[1:]


def _content_tokens(text: str) -> list[str]:
    """Content words, plus any token that contains a digit.

    Args:
        text (str): Label, phrase, or sentence fragment.

    Returns:
        list[str]: Lowercased tokens. Function words are dropped.
        ``2`` from ``2-back`` is kept so the two loads stay distinct.
    """
    tokens: list[str] = []
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if any(character.isdigit() for character in token):
            tokens.append(token)
            continue
        if len(token) >= 3 and token not in _SIDE_STOP_WORDS:
            tokens.append(token)
    return tokens


def _label_tokens(label: str, abbreviations: dict[str, str] | None) -> list[str]:
    tokens = _content_tokens(label)
    if not abbreviations:
        return tokens
    label_words = {word.lower() for word in re.findall(r"[A-Za-z0-9]+", label)}
    expanded: list[str] = []
    for key, expansion in abbreviations.items():
        if str(key).lower() in label_words:
            expanded.extend(_content_tokens(expansion))
    return tokens + expanded


def _word_list(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _plural_stem(token: str) -> str:
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def _tokens_match(left: str, right: str) -> bool:
    if left == right:
        return True
    if _plural_stem(left) == right or _plural_stem(right) == left:
        return min(len(left), len(right)) >= 2
    if left in _DIRECTION_WORDS or right in _DIRECTION_WORDS:
        return False
    if len(left) >= 4 and len(right) >= 4 and (
        left.startswith(right) or right.startswith(left)
    ):
        return True
    return False


def _distinctive_tokens(side: list[str], other: list[str]) -> list[str]:
    kept: list[str] = []
    for token in side:
        if any(_tokens_match(token, other_token) for other_token in other):
            continue
        kept.append(token)
    return kept


def _side_index(
    words: list[str], side_tokens: list[str], other_tokens: list[str]
) -> int | None:
    if not side_tokens:
        return None
    wanted = _distinctive_tokens(side_tokens, other_tokens) or side_tokens
    for index, word in enumerate(words):
        if any(_tokens_match(word, token) for token in wanted):
            return index
    return None


def _any_token_present(text: str, tokens: list[str]) -> bool:
    words = _word_list(text)
    return any(
        _tokens_match(word, token) for word in words for token in tokens
    )


def _blank_side_words(text: str, left_tokens: list[str], right_tokens: list[str]) -> str:
    """Replace condition-name tokens with spaces so they cannot be direction words.

    Args:
        text (str): Sentence to search.
        left_tokens (list[str]): Left-side content tokens.
        right_tokens (list[str]): Right-side content tokens.

    Returns:
        str: The sentence with those tokens blanked and every other character kept.
    """
    side_tokens = left_tokens + right_tokens

    def replace(match: re.Match[str]) -> str:
        word = match.group().lower()
        if any(_tokens_match(word, token) for token in side_tokens):
            return " " * len(match.group())
        return match.group()

    return re.sub(r"[A-Za-z0-9]+", replace, text)


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    for word in words:
        if re.search(rf"\b{re.escape(word)}\b", text, re.I):
            return True
    return False


def _operator_reason(operator: str) -> str:
    if operator in {">", "<"}:
        return "direction"
    return "operator_kind"


def _relation_word_hits(text: str) -> set[str]:
    return {
        pattern
        for pattern in _RELATION_WORD_PATTERNS
        if re.search(pattern, text, re.I)
    }
