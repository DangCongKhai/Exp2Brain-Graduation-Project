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
_GREATER_WORDS = ("greater", "higher", "more", ">")
_LESS_WORDS = ("less", "lower", "<")
_VERSUS_WORDS = ("versus", "vs", "compared")
_OPERATOR_WORDS = {
    ">": _GREATER_WORDS,
    "<": _LESS_WORDS,
    "vs": _VERSUS_WORDS,
    "minus": ("minus",),
}
_HEMISPHERE_TOKENS = {"rh", "lh", "left", "right"}
_GLUED_CONDITION_ENDINGS = ("baseline", "control", "action", "rest", "task")
_TASK_FRAMES = (
    ("During the {task}, {clause}.", "{clause} during the {task}."),
    ("In the {task}, {clause}.", "{clause} in the {task}."),
    ("For the {task}, {clause}.", "{clause} for the {task}."),
    (
        "While performing the {task}, {clause}.",
        "{clause} while performing the {task}.",
    ),
)


def assigned_task_frame(table_id: str, block_index: int) -> str:
    """Pick one task-frame template for a block inside a table.

    Args:
        table_id (str): Table id. The same table always starts at the same frame.
        block_index (int): Position of the block inside that table.

    Returns:
        str: A leading or trailing ``_TASK_FRAMES`` template.
        Consecutive blocks in one table do not share the same stem.
    """
    digest = int(hashlib.sha256(table_id.encode("utf-8")).hexdigest()[:8], 16)
    slot = digest + max(0, block_index)
    leading, trailing = _TASK_FRAMES[slot % len(_TASK_FRAMES)]
    task_last = (slot % 2) == 1
    if task_last:
        return trailing
    return leading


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
    """Cue words a fluent sentence must and must not use.

    Args:
        relation (BlockRelation): Question built from the block label.

    Returns:
        tuple[list[list[str]], list[str]]: ``(must_include, must_not_include)``.
        Each inner list is a set of alternatives. The sentence needs one
        phrase from every inner list. Greater-than and less-than records
        do not add a required phrase.
    """
    must_include: list[list[str]] = []
    must_not_include: list[str] = []
    if (
        relation.relation_kind == RelationKind.DIRECTIONAL_CONTRAST
        and relation.operator == "vs"
    ):
        must_include.append(["versus", "vs", "compared"])
        must_not_include.extend(["greater", "higher", "more", "less", "lower"])
    elif relation.relation_kind == RelationKind.MAIN_EFFECT:
        must_include.append(["main effect"])
    elif relation.relation_kind == RelationKind.ASSOCIATION:
        must_include.append(["associated with", "correlat", "covar"])
        must_not_include.append("contrast between")
    if relation.map_kind == MapKind.CONNECTIVITY:
        must_include.append(["connectivity", "PPI", "psychophysiological"])
    return must_include, must_not_include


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
    """Check that a sentence still states the relation record.

    Args:
        sentence (str): Rewritten block sentence.
        relation (BlockRelation): Question the sentence must render.
        abbreviations (dict[str, str] | None): Allowed expansions.
        label_text (str): Raw label, used for acronym checks.

    Returns:
        tuple[bool, str]: ``(ok, reason)``. ``reason`` is ``ok`` when the
        sentence keeps the operator, the question type, and the acronyms.
    """
    text = normalize_text(sentence)
    lowered = text.lower()
    if not lowered:
        return False, "empty"
    acronym_ok, acronym_reason = _acronym_fidelity(
        text, label_text, abbreviations or {}
    )
    if not acronym_ok:
        return False, acronym_reason
    if relation.relation_kind == RelationKind.DIRECTIONAL_CONTRAST:
        if not _direction_matches(lowered, relation):
            return False, "direction"
    elif relation.relation_kind == RelationKind.ASSOCIATION:
        if not _ASSOCIATION_WORD.search(lowered):
            return False, "association"
        if "contrast between" in lowered:
            return False, "association"
    elif relation.relation_kind == RelationKind.MAIN_EFFECT:
        if "main effect" not in lowered:
            return False, "main_effect"
    if relation.map_kind == MapKind.CONNECTIVITY:
        if not _CONNECTIVITY.search(lowered):
            return False, "connectivity"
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
    task_last = ((digest // 16) % 2) == 1
    if _task_contains_side(task_text, relation):
        task_last = True
    if task_text == "The experiment":
        if task_last:
            return f"{_capitalize_clause(clause)} in the experiment."
        return f"In the experiment, {clause}."
    leading, trailing = _TASK_FRAMES[digest % len(_TASK_FRAMES)]
    if task_last:
        return trailing.format(task=task_text, clause=_capitalize_clause(clause))
    return leading.format(task=task_text, clause=clause)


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


_DIRECTION_CLAIM_WORDS = ("greater", "higher", "more", "less", "lower")


def _has_direction_claim(lowered: str) -> bool:
    """True when the sentence states a greater/less direction.

    Args:
        lowered (str): Normalized sentence.

    Returns:
        bool: Whether a direction word or inequality symbol appears.
    """
    for word in _DIRECTION_CLAIM_WORDS:
        if _phrase_index(lowered, word) >= 0:
            return True
    return re.search(r"(?<!\w)[<>](?!\w)", lowered) is not None


def _direction_matches(lowered: str, relation: BlockRelation) -> bool:
    """Accept directional noise except a versus record written as greater/less.

    Args:
        lowered (str): Normalized sentence.
        relation (BlockRelation): Question the sentence must render.

    Returns:
        bool: False only for a ``vs`` record that claims a direction.
    """
    if relation.operator != "vs":
        return True
    return not _has_direction_claim(lowered)


def _phrase_index(lowered: str, phrase: str) -> int:
    """Index of a whole word or phrase in the sentence.

    Args:
        lowered (str): Normalized sentence.
        phrase (str): Side, acronym, or expansion to find.

    Returns:
        int: Start index, or -1 when the phrase is absent.
    """
    cleaned = " ".join(phrase.lower().split())
    if not cleaned:
        return -1
    match = re.search(rf"(?<!\w){re.escape(cleaned)}(?!\w)", lowered)
    if match is None:
        return -1
    return match.start()


def _word_index(lowered: str, word: str) -> int:
    """Index of a word, also accepting a trailing plural s.

    Args:
        lowered (str): Normalized sentence.
        word (str): One expansion word.

    Returns:
        int: Start index, or -1 when the word is absent.
    """
    direct = _phrase_index(lowered, word)
    if direct >= 0:
        return direct
    if len(word) < 4:
        return -1
    if word.endswith("s"):
        singular = _phrase_index(lowered, word[:-1])
        if singular >= 0:
            return singular
    return _phrase_index(lowered, f"{word}s")


def _expansion_word_index(lowered: str, expansion: str) -> int:
    """Index when every long word of an expansion appears in the sentence.

    Args:
        lowered (str): Normalized sentence.
        expansion (str): Dictionary expansion for one acronym.

    Returns:
        int: Earliest long-word index, or -1 when any long word is missing.
        An expansion with no long words does not match on its own.
    """
    words = re.findall(r"[A-Za-z]{4,}", expansion.lower())
    if not words:
        return -1
    positions: list[int] = []
    for word in words:
        index = _word_index(lowered, word)
        if index < 0:
            return -1
        positions.append(index)
    return min(positions)


def _side_position(
    lowered: str,
    side: str,
    abbreviations: dict[str, str],
) -> int:
    """Index of a contrast side, its expansion, or the expansion's long words.

    Args:
        lowered (str): Normalized sentence.
        side (str): Condition name from the relation record.
        abbreviations (dict[str, str]): Acronym expansions for this paper.

    Returns:
        int: Earliest match, or -1 when the side is absent.
    """
    positions: list[int] = []
    direct = _phrase_index(lowered, side)
    if direct >= 0:
        positions.append(direct)
    for key, expansion in abbreviations.items():
        if key.lower() != side.lower() or not expansion:
            continue
        expanded = _phrase_index(lowered, expansion)
        if expanded >= 0:
            positions.append(expanded)
        word_index = _expansion_word_index(lowered, expansion)
        if word_index >= 0:
            positions.append(word_index)
    if not positions:
        return -1
    return min(positions)


def _acronym_fidelity(
    sentence: str,
    label_text: str,
    abbreviations: dict[str, str],
) -> tuple[bool, str]:
    lowered = sentence.lower()
    for token, expansion in _enforced_acronyms(label_text, abbreviations):
        accepted = {token: expansion} if expansion else {}
        if _side_position(lowered, token, accepted) < 0:
            return False, "abbreviation"
    return True, "ok"


def _enforced_acronyms(
    label_text: str,
    abbreviations: dict[str, str],
) -> list[tuple[str, str]]:
    """Dictionary acronyms that the sentence must keep.

    Args:
        label_text (str): Raw label.
        abbreviations (dict[str, str]): Accepted expansions.

    Returns:
        list[tuple[str, str]]: ``(token, expansion)`` for all-capital tokens
        and tokens with a capital after the first letter. Title-case words
        are omitted.
    """
    found: list[tuple[str, str]] = []
    for key, expansion in abbreviations.items():
        token = str(key).strip()
        if not token or not _is_real_acronym(token):
            continue
        if re.search(rf"\b{re.escape(token)}\b", label_text or "") is None:
            continue
        found.append((token, expansion))
    return found


def _is_real_acronym(token: str) -> bool:
    letters = [character for character in token if character.isalpha()]
    if len(letters) < 2:
        return False
    if all(character.isupper() for character in letters):
        return True
    return any(character.isupper() for character in token[1:])


def fidelity_missing_fragment(
    sentence: str,
    relation: BlockRelation,
    *,
    abbreviations: dict[str, str] | None = None,
    label_text: str = "",
) -> str:
    """Name the contrast word a failed sentence does not contain.

    Args:
        sentence (str): Rewritten block sentence.
        relation (BlockRelation): Question the sentence must render.
        abbreviations (dict[str, str] | None): Allowed expansions.
        label_text (str): Raw label, used for acronym checks.

    Returns:
        str: Missing side, acronym, or operator word. Empty when the check passes.
    """
    accepted = abbreviations or {}
    ok, reason = relation_fidelity(
        sentence,
        relation,
        abbreviations=accepted,
        label_text=label_text,
    )
    if ok:
        return ""
    lowered = normalize_text(sentence).lower()
    if reason == "abbreviation":
        for token, expansion in _enforced_acronyms(label_text, accepted):
            accepted_token = {token: expansion} if expansion else {}
            if _side_position(lowered, token, accepted_token) < 0:
                return token
        return "abbreviation"
    if reason == "direction":
        for word in _DIRECTION_CLAIM_WORDS:
            if _phrase_index(lowered, word) >= 0:
                return word
        return "versus"
    if reason == "main_effect":
        return "main effect"
    if reason == "association":
        return "associated with"
    if reason == "connectivity":
        return "connectivity"
    return reason or "text"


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
