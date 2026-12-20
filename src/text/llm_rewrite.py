"""LLM rewrite layer with a deterministic fallback rewriter."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from src.ai.base import JSONClient, UsageMeter
from src.schemas import (
    BlockRelation,
    BlockTextBundle,
    PaperContextLLMResponse,
    PaperTextBundle,
    TableRewriteLLMResponse,
    TextStructured,
    construct_abbreviations,
    join_rewrite_text,
)
from src.text.relation import (
    assigned_task_frame,
    build_block_relation,
    fidelity_missing_fragment,
    literal_relation_sentence,
    relation_fidelity,
    relation_preserved,
    relation_signature,
    relation_word_constraints,
)
from src.tables.chrome import is_chrome_label
from src.tables.coords import normalize_text

logger = logging.getLogger(__name__)



_REWRITE_SYSTEM = """\
You rewrite neuroimaging paper context into task-level text.
Return JSON only. No markdown fences or commentary.
"""

_PAPER_INSTRUCTIONS = """\
# Role & Task
You are a precise data extraction assistant. Extract the shared experiment context from the given paper title, abstract, and methods.

# Output Format
Return valid JSON ONLY. Do not include markdown code blocks or explanations outside the JSON object:
{
  "experiments": [
    {
      "task": "...",
      "stimuli": "..."
    }
  ],
  "abbreviations": {
    "AD": "Alzheimer's disease",
    "CN": "cognitively normal"
  }
}

# Critical Constraints
- experiments: a list of paradigms run or synthesized in THIS paper. Always a list.
- task: a short paradigm name from methods or article title if relevant. Must not name brain regions.
- stimuli: a plain string, never a JSON array. Leave empty rather than inventing.
- Do not copy included-study task lists from a literature-review or ALE catalog table.
- Peak-table subset names (combination vs generation, verbal vs non-verbal) are map identities, not separate experiments.

# Abbreviations
- Extract verified acronym expansions from the given title, abstract, and methods. Sibling of experiments. Use {} if none.
- Extract only study-specific acronyms (clinical groups, tasks, conditions).
- Do NOT extract generic imaging or coordinate-space jargon such as fMRI, MRI, MNI, PET, EEG, BA, or ROI.
- Do not invent expansions. Do not put expansions into task.
- If the given context does not define an acronym, omit it from abbreviations. In task and stimuli, keep the acronym; do not drop the field.
- Do not blank a real unexpanded abbreviation.

# Meta-Analysis (ALE/GingerALE)
If methods are a meta-analysis, ALE, GingerALE, or "we reviewed N studies", emit exactly one experiment:
- task: a short umbrella name (e.g. creative cognition ALE meta-analysis, resting state functional MRI). Do not leave it empty.
- stimuli: empty unless this paper itself presented stimuli.

# Guardrails (Strict Exclusions)
- Do NOT mention brain regions, coordinates, BA, clusters, voxels, t-values, or p-values.
- Do not invent stimuli.
- Do not extract subjects, sample size, scanner details, inclusion criteria, BMI, handedness, or medication.
"""

_TABLE_INSTRUCTIONS = """\
# Role & Task
You are a precise data extraction assistant. Your task is to rewrite each peak-table block into one short query-like sentence.

# Output Format
Return valid JSON ONLY. Do not include markdown code blocks or explanations outside the JSON object:
{"blocks": [{"block_id": "...", "text": "..."}]}

# Critical Constraints
- Use ONLY block_id values listed in the payload. Do not invent ids.
- Write exactly ONE fluent sentence per block that a user would type to retrieve this map.
- Text length for each block: one short query-like sentence of at least 5 words.
- Do not open with "Activation was". Lead with the conditions or the task. The word "activation" itself is allowed.
- Structure: Do not fragment the sentence into labeled slots (e.g., Task:, Stimuli:), stacked fragments, or table chrome.

# Content Integration Rules
- Include: The matching 'paper_context.experiments' task, known stimuli from that experiment, and this block's contrast from 'block_labels'.
- Fallback: If 'block_labels' is empty, extract the contrast from the caption without copying the caption prose.
- Abbreviations: Expand study-specific abbreviations from 'paper_context.abbreviations' and 'table_notes' (e.g., AD -> Alzheimer's disease). Keep the acronym if no expansion is provided. Do NOT expand generic imaging terms (fMRI, MRI, MNI). Do not invent an expansion. Ignore statistical footnotes in 'table_notes'.
- Relation: Write a fluent sentence for this block's relation. Do not paste a template. must_include is an optional soft hint of useful phrases; prefer them when they fit, but do not force awkward wording. Condition names may contain words such as less, higher, or more. A versus block should prefer versus, vs, or compared. A greater-than or less-than block may say greater, higher, less, or lower. An association may say associated with, correlated, or covaried. Different blocks follow their own relation records.
- Task placement: Use this block's task_frame. Fill {clause} with the short relation clause and {task} with the experiment task. Do not change the frame.
- Meta-Analysis (ALE/GingerALE): Keep the umbrella task from 'paper_context'. The map identity is this block's subset/contrast. Ensure different contrasts in the same table yield distinct sentences. Do not blend multiple experiments.
- If paper_context.experiments has several items, pick the one that matches this table.
- Do not invent stimuli.

# Guardrails (Strict Exclusions)
- Do NOT mention: subjects, sample sizes, scanner details, brain regions, coordinates, BA, clusters, voxels, t-values, p-values, or ALE values.
- Do NOT use phrases describing the table structure rather than the experiment itself.
- Do not copy table chrome, section letters, Z/p/k/FWE, or caption prose.

# Examples
GOOD:
- Greater-than: "Active choice greater than passive choice in the balloon analog risk task."
- Less-than: "No-go trials lower than go trials in the go/no-go task."
- Versus: "Congruent versus incongruent trials in the flanker task."
- Minus: "Faces minus houses in the localizer task."
- Main effect: "Main effect of group on inhibition in the stop signal task."
- Association: "Activation correlated with anxiety scores in the n-back task."
- Connectivity, greater-than: "Amygdala connectivity higher for threat than neutral trials in the emotion task."
- Greater-than, meta-analysis: "Combination greater than generation in the creative cognition ALE meta-analysis."

BAD:
- Template, not a sentence: "Balloon Analog Risk Task with the contrast between active and passive choice conditions."
- Association written as a contrast: "Picture Imagination Task with the contrast between higher anxiety and catastrophizing scores."
- Table chrome: "Locations of clusters with significant ALE values for ..."
- Table chrome: "The table displays ..."
- Table chrome: "Summary of results for the contrast ..."
- Table chrome: "Peak activations in ..."
"""

_TASK_RETRY_REMINDER = """\
# Retry note
The previous output is invalid if it is not well-formed JSON of the required shape, if experiments is empty, or if every task is blank.
task is required. 

** Write a short paradigm name you found from the methods, paper title, or abstract already in the payload. **
Do not leave task empty. Do not return [] or a broken object.
Each experiments item must have a non-empty task.
Do not copy included-study task lists. A meta-analysis needs one umbrella task, not one item per source paper.
"""

_TABLE_TEXT_RETRY_REMINDER = """\
# Retry note
Every listed block_id must have a non-empty short query-like sentence of at least 5 words.
Include the experiment task and this block's contrast.
Expand study-specific abbreviations when writing; keep the acronym if unknown.
Do not mention anatomy, clusters, ALE values, or "locations of clusters".
Do not mention hemisphere, hemispheres, RH, LH, or other anatomy from table_notes.
table_notes are for task/group acronyms only.
If block_labels are empty, the caption contrast is the map identity (e.g. JRD > SOP).
Pick the paper_context.experiments item whose name appears in the caption; do not default to the first experiment.
Do not copy the caption or write "the table displays".
Do not invent stimuli. Do not leave text empty.
Prefer each block's must_include cues when they fit. Do not paste a canned clause.
"""

REWRITE_MAX_RETRIES = 3
REWRITE_TEMPERATURES = (0.1, 0.2, 0.3, 0.3)
TEXT_ORIGIN_LLM = "llm"
TEXT_ORIGIN_HEURISTIC_EMPTY = "heuristic_empty"
TEXT_ORIGIN_HEURISTIC = "heuristic"
TEXT_ORIGIN_LITERAL = "literal"


def rewrite_temperature(attempt_index: int) -> float:
    """Return the rewrite sampling temperature for a 0-based attempt."""
    last_index = len(REWRITE_TEMPERATURES) - 1
    bounded_index = min(max(int(attempt_index), 0), last_index)
    return REWRITE_TEMPERATURES[bounded_index]


class TextRewriter(Protocol):
    def rewrite(self, bundle: BlockTextBundle) -> TextStructured: ...

    def rewrite_paper(self, paper: PaperTextBundle) -> dict[str, TextStructured]: ...


def block_text_key(table_id: str, block_id: str) -> str:
    return f"{table_id}::{block_id}"


def load_anatomy_lexicon(termcategories_csv: Path | None) -> set[str]:
    """Return a compact anatomy lexicon for leakage checks.

    Full NeuroQuery termcategories has ~40k terms and is too large for
    per-document regex scanning. Prefer a curated core set, optionally
    extended with short anatomy-category terms.

    Args:
        termcategories_csv (Path | None): Optional NeuroQuery categories CSV.

    Returns:
        set[str]: Lowercase anatomy terms used for leakage detection.
    """
    core = {
        "cortex",
        "gyrus",
        "sulcus",
        "thalamus",
        "amygdala",
        "hippocampus",
        "putamen",
        "caudate",
        "cerebellum",
        "insula",
        "precuneus",
        "cuneus",
        "fusiform",
        "lingual",
        "occipital",
        "parietal",
        "frontal",
        "temporal",
        "premotor",
        "orbitofrontal",
        "striatum",
        "accumbens",
        "cingulate",
        "brainstem",
        "midbrain",
        "pons",
        "medulla",
        "hypothalamus",
        "pallidum",
        "claustrum",
        "ventricle",
        "white matter",
        "gray matter",
        "brodmann",
        "hemisphere",
        "hemispheres",
    }
    if termcategories_csv is None or not termcategories_csv.exists():
        return core
    try:
        import pandas as pd

        dataframe = pd.read_csv(termcategories_csv)
        if "term" not in dataframe.columns or "category" not in dataframe.columns:
            return core
        for _, row in dataframe.iterrows():
            term = str(row["term"]).lower().strip()
            category = str(row["category"]).lower()
            if len(term) < 5 or len(term) > 30 or " " in term:
                continue
            if any(key in category for key in ("anat", "region", "structure")):
                core.add(term)
            if len(core) > 400:
                break
    except Exception:
        pass
    return core


def has_region_leakage(text: str, lexicon: set[str]) -> bool:
    lowered = text.lower()
    for term in lexicon:
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            return True
    return False


_CAPTION_CHROME = re.compile(
    r"(?i)("
    r"\blocations of clusters\b|"
    r"\bsignificant ale values\b|"
    r"\bale values\b|"
    r"\bthe table displays\b|"
    r"\bthis table (?:shows|displays)\b|"
    r"\bsummary of results\b|"
    r"\bpeak activations?\b|"
    r"\bbrain regions\b|"
    r"\bclusters with\b"
    r")"
)


def has_caption_chrome(text: str) -> bool:
    """True when the sentence describes the table instead of the experiment."""
    return bool(_CAPTION_CHROME.search(text or ""))


def _training_sentence(structured: TextStructured) -> str:
    """Return the sentence training should learn.

    Args:
        structured (TextStructured): Model sentence and optional literal fallback.

    Returns:
        str: ``fallback_text`` when the fidelity check failed, otherwise ``text``.
    """
    return (structured.fallback_text or structured.text or "").strip()


def quality_ok(
    structured: TextStructured,
    lexicon: set[str],
    *,
    require_task: bool = False,
) -> tuple[bool, str]:
    """Return whether the training sentence is usable.

    Args:
        structured (TextStructured): Sentence and optional Call 1 provenance.
        lexicon (set[str]): Anatomy terms used for leakage detection.
        require_task (bool): If True, a blank training sentence is rejected.

    Returns:
        tuple[bool, str]: ``(ok, reason)`` where reason is ``ok`` or a reject code.
    """
    if require_task and not _training_sentence(structured):
        return False, "missing_task"
    text = _training_sentence(structured)
    if not text.strip():
        return False, "empty"
    if len(text.split()) > 512:
        return False, "too_long"
    if has_region_leakage(text, lexicon):
        return False, "region_leakage"
    if has_caption_chrome(text):
        return False, "caption_chrome"
    return True, "ok"


_SUMMARY_CONTRAST = re.compile(
    r"(?i)^summary of results for (?:the )?contrast\s+(.+)$"
)
_SUMMARY_MAIN_EFFECT = re.compile(
    r"(?i)^summary of results for (?:the )?main effect of\s+(.+)$"
)
_IN_GROUP_TAIL = re.compile(
    r"(?i)\s+in\s+(?:patient\b|the control\b|controls\b|the\b).*$"
)
_ALE_CLUSTER_CAPTION = re.compile(
    r"(?i)^(?:the table displays\s+)?locations of clusters with "
    r"significant ale values for\s+(.+)$"
)


def clean_contrast_caption(text: str) -> str:
    """Pull A > B or a main-effect phrase out of a results-caption sentence."""
    raw = normalize_text(text)
    if not raw:
        return ""
    ale_match = _ALE_CLUSTER_CAPTION.match(raw)
    if ale_match:
        return ale_match.group(1).strip(" .")
    main_match = _SUMMARY_MAIN_EFFECT.match(raw)
    if main_match:
        body = _IN_GROUP_TAIL.sub("", main_match.group(1)).strip(" .")
        body = body.replace("—", " > ").replace("–", " > ")
        return f"main effect of {body}".strip()
    contrast_match = _SUMMARY_CONTRAST.match(raw)
    if contrast_match:
        raw = contrast_match.group(1)
        raw = _IN_GROUP_TAIL.sub("", raw).strip(" .")
    raw = raw.replace("—", " > ").replace("–", " > ")
    raw = re.sub(r"\s+", " ", raw)
    return raw.strip(" .")


def heuristic_block_sentence(task: str, stimuli: str, contrast: str) -> str:
    """Build a natural fallback sentence from Call 1 fields and a contrast."""
    contrast = join_rewrite_text(contrast) or "the main experimental contrast"
    task = join_rewrite_text(task)
    stimuli = join_rewrite_text(stimuli)
    if task and stimuli:
        return f"{task} with {stimuli}, contrast {contrast}."
    if task:
        return f"{task} with the contrast between {contrast}."
    return f"fMRI experiment with the contrast between {contrast}."


def task_copies_title(task: str, title: str) -> bool:
    """True when task is a verbatim or near-verbatim copy of the article title.

    A short title word inside a longer paradigm name is allowed. A short task
    that happens to appear inside a long title is also allowed.
    """
    task_norm = normalize_text(task).lower()
    title_norm = normalize_text(title).lower()
    if not task_norm or not title_norm:
        return False
    if task_norm == title_norm:
        return True
    if title_norm not in task_norm:
        return False
    title_words = title_norm.split()
    if len(title_words) >= 8:
        return True
    return len(title_norm) / max(len(task_norm), 1) >= 0.8


def reject_title_as_task(structured: TextStructured, title: str) -> bool:
    """Blank task when it copies the article title.

    Returns:
        bool: True if task was cleared.
    """
    if task_copies_title(structured.task, title):
        structured.task = ""
        return True
    return False


def _effect_from_bundle(bundle: BlockTextBundle) -> str:
    labels = bundle.block_labels
    parts: list[str] = []
    if labels.outer and not is_chrome_label(labels.outer):
        parts.append(normalize_text(labels.outer))
    if labels.inner and not is_chrome_label(labels.inner):
        parts.append(normalize_text(labels.inner))
    if parts:
        return " / ".join(parts)
    return clean_contrast_caption(bundle.caption or "")


def _paper_context_from_mapping(data: dict) -> list[dict]:
    experiments: list[dict] = []
    raw_experiments = data.get("experiments") or []
    if not isinstance(raw_experiments, list):
        return []
    for item in raw_experiments:
        if not isinstance(item, dict):
            continue
        experiments.append(
            {
                "task": join_rewrite_text(item.get("task")),
                "stimuli": join_rewrite_text(item.get("stimuli")),
            }
        )
    return experiments


def _abbreviations_from_mapping(data: dict) -> dict[str, str]:
    raw = data.get("abbreviations") or {}
    return construct_abbreviations(raw)


def _expansion_words_occur(phrase: str, source_lower: str) -> bool:
    words = [word.lower() for word in re.findall(r"[A-Za-z]{4,}", phrase)]
    if not words:
        return phrase.lower() in source_lower
    return all(word in source_lower for word in words)


def _abbreviations_found_in_source(
    abbreviations: dict[str, str],
    source_text: str,
) -> dict[str, str]:
    """Drop expansions whose long words are not in the paper.

    Args:
        abbreviations (dict[str, str]): Call 1 dictionary.
        source_text (str): Title, abstract, methods, and table notes.

    Returns:
        dict[str, str]: Expansions written with the paper's own words.
    """
    source = source_text.lower()
    kept: dict[str, str] = {}
    for token, expansion in abbreviations.items():
        if _expansion_words_occur(expansion, source):
            kept[token] = expansion
    return kept


def _task_named_in_sentence(sentence: str, experiments: list[dict]) -> str:
    """Return the one experiment task that the sentence names.

    Args:
        sentence (str): Model sentence.
        experiments (list[dict]): Call 1 experiments.

    Returns:
        str: The task when exactly one experiment name occurs in the sentence.
    """
    lowered = (sentence or "").lower()
    found: list[str] = []
    for experiment in experiments:
        task = join_rewrite_text(experiment.get("task"))
        if task and task.lower() in lowered and task not in found:
            found.append(task)
    if len(found) == 1:
        return found[0]
    return ""


def _assign_experiment_ids(experiments: list[dict]) -> list[dict]:
    """Drop blank tasks and stamp unique 1..n experiment ids.

    Args:
        experiments (list[dict]): Call 1 experiment dicts.

    Returns:
        list[dict]: Kept experiments with experiment_id "1" .. "n".
    """
    kept = [
        experiment
        for experiment in experiments
        if join_rewrite_text(experiment.get("task"))
    ]
    assigned: list[dict] = []
    for index, experiment in enumerate(kept, start=1):
        assigned.append({**experiment, "experiment_id": str(index)})
    return assigned


def _paper_tasks_missing(experiments: list[dict], title: str) -> bool:
    if not experiments:
        return True
    for experiment in experiments:
        task = join_rewrite_text(experiment.get("task"))
        if task and not task_copies_title(task, title):
            return False
    return True


_PARSE_STATUS_RAW_TEXT_LIMIT = 4000


def _attach_parse_status(data: dict, client: Any) -> dict:
    """Copy client parse flags onto the JSON dict when the client records them."""
    payload = dict(data) if isinstance(data, dict) else {}
    if not hasattr(client, "last_parse_ok"):
        return payload
    raw_text = getattr(client, "last_raw_text", "") or ""
    payload["raw_text"] = raw_text[:_PARSE_STATUS_RAW_TEXT_LIMIT]
    payload["parse_ok"] = bool(client.last_parse_ok)
    payload["parse_error"] = getattr(client, "last_parse_error", "") or ""
    payload["schema_ok"] = bool(getattr(client, "last_schema_ok", True))
    return payload


def _paper_context_needs_retry(paper_data: dict, title: str) -> bool:
    """True when Call 1 JSON is empty, malformed, or has no usable task."""
    if not isinstance(paper_data, dict) or not paper_data:
        return True
    if paper_data.get("parse_ok") is False:
        return True
    if paper_data.get("schema_ok") is False:
        return True
    raw_experiments = paper_data.get("experiments")
    if not isinstance(raw_experiments, list):
        return True
    return _paper_tasks_missing(
        _paper_context_from_mapping(paper_data), title
    )


def _sole_experiment(experiments: list[dict]) -> dict | None:
    if len(experiments) == 1:
        return experiments[0]
    return None


def _block_text_from_table_data(table_data: dict) -> dict[str, str]:
    assigned: dict[str, str] = {}
    for item in table_data.get("blocks") or []:
        if not isinstance(item, dict):
            continue
        block_id = str(item.get("block_id") or "")
        if not block_id:
            continue
        assigned[block_id] = join_rewrite_text(item.get("text"))
    return assigned


def _table_text_needs_retry(
    table_data: dict,
    table_blocks: list[BlockTextBundle],
) -> bool:
    if table_data.get("parse_ok") is False:
        return True
    if table_data.get("schema_ok") is False:
        return True
    assigned = _block_text_from_table_data(table_data)
    for block in table_blocks:
        text = assigned.get(block.block_id, "")
        if not text.strip():
            return True
    return False


def _fidelity_failures(
    table_data: dict,
    table_blocks: list[BlockTextBundle],
    abbreviations: dict,
    relations_by_block_id: dict[str, BlockRelation],
) -> list[tuple[BlockTextBundle, BlockRelation, str]]:
    """Blocks whose sentence does not match the relation record."""
    assigned = _block_text_from_table_data(table_data)
    failures: list[tuple[BlockTextBundle, BlockRelation, str]] = []
    for block in table_blocks:
        relation = relations_by_block_id[block.block_id]
        label_text = (
            f"{block.block_labels.outer or ''} {block.block_labels.inner or ''}"
        )
        sentence = assigned.get(block.block_id, "")
        ok, reason = relation_fidelity(
            sentence,
            relation,
            abbreviations=abbreviations,
            label_text=label_text,
        )
        if ok:
            preserved, reason = relation_preserved(
                sentence,
                relation,
                abbreviations=abbreviations,
            )
            ok = preserved
        if not ok:
            failures.append((block, relation, reason))
    return failures


def _fidelity_reminder(
    failures: list[tuple[BlockTextBundle, BlockRelation, str]],
) -> str:
    """Quote the relation records the previous sentences missed."""
    if not failures:
        return ""
    lines = [
        "The previous sentences do not match these relation records.",
        "Rewrite each listed block so the sentence states that record.",
    ]
    for block, relation, reason in failures:
        lines.append(
            f"- {block.block_id} failed {reason}: {relation.model_dump()}"
        )
    return "\n".join(lines) + "\n"


def _collapse_duplicate_sentences(
    paper: PaperTextBundle,
    assigned: dict[str, TextStructured],
) -> dict[str, TextStructured]:
    """Store a literal fallback when one sentence covers different relations.

    Args:
        paper (PaperTextBundle): Source labels and captions.
        assigned (dict[str, TextStructured]): Sentences from Call 2.

    Returns:
        dict[str, TextStructured]: Same mapping. ``text`` stays the model
        sentence. ``fallback_text`` holds the literal for each relation.
    """
    grouped: dict[str, list[BlockTextBundle]] = defaultdict(list)
    for block in paper.blocks:
        key = block_text_key(block.table_id, block.block_id)
        structured = assigned.get(key)
        if structured is None:
            continue
        folded = " ".join(structured.text.lower().split())
        if folded:
            grouped[folded].append(block)
    for blocks in grouped.values():
        if len(blocks) < 2:
            continue
        relations = {
            block_text_key(block.table_id, block.block_id): build_block_relation(
                block.block_labels, block.caption
            )
            for block in blocks
        }
        signatures = {
            relation_signature(relation) for relation in relations.values()
        }
        if len(signatures) < 2:
            continue
        for block in blocks:
            key = block_text_key(block.table_id, block.block_id)
            previous = assigned[key]
            assigned[key] = previous.model_copy(
                update={
                    "fallback_text": literal_relation_sentence(
                        previous.task, relations[key]
                    )
                }
            )
    return assigned


def _structured_from_sentence(
    text: str,
    *,
    experiments: list[dict],
) -> TextStructured:
    sole = _sole_experiment(experiments)
    return TextStructured(
        text=text,
        task=join_rewrite_text(sole.get("task")) if sole else "",
        stimuli=join_rewrite_text(sole.get("stimuli")) if sole else "",
    )


class HeuristicRewriter:
    """Deterministic rewriter used when no LLM API is configured."""

    def __init__(self) -> None:
        self.n_task_title_rejected = 0
        self.last_text_origins: dict[str, str] = {}

    def rewrite(self, bundle: BlockTextBundle) -> TextStructured:
        contrast = _effect_from_bundle(bundle)
        return TextStructured(
            text=heuristic_block_sentence("", "", contrast),
            task="",
            stimuli="",
        )

    def rewrite_paper(self, paper: PaperTextBundle) -> dict[str, TextStructured]:
        self.last_text_origins = {}
        out: dict[str, TextStructured] = {}
        for block in paper.blocks:
            structured = self.rewrite(block)
            if reject_title_as_task(structured, paper.title):
                self.n_task_title_rejected += 1
            key = block_text_key(block.table_id, block.block_id)
            out[key] = structured
            self.last_text_origins[key] = TEXT_ORIGIN_HEURISTIC
        return out


class LLMRewriter:
    """Task/contrast rewrite via Gemini or a local OpenAI-compatible server."""

    def __init__(
        self,
        client: JSONClient | None = None,
        provider: str = "gemini",
    ) -> None:
        from src.ai import get_json_client

        self.client = client or get_json_client(provider)
        self._heuristic = HeuristicRewriter()
        self.usage_meter: UsageMeter | None = None
        self.n_task_title_rejected = 0
        self.n_task_retries = 0
        self.n_table_rewrites = 0
        self.n_table_name_retries = 0
        self.last_call1: dict | None = None
        self.last_call2_by_table: dict[str, dict] = {}
        self.last_text_origins: dict[str, str] = {}
        self.last_fidelity_failures: list[dict] = []
        self.last_relation_mismatches: list[dict] = []

    def rewrite(
        self,
        bundle: BlockTextBundle,
        temperature: float = rewrite_temperature(0),
    ) -> TextStructured:
        """Rewrite one block with empty paper context. Prefer ``rewrite_paper``."""
        paper = PaperTextBundle(
            pmid=bundle.pmid,
            pmcid=bundle.pmcid,
            blocks=[bundle],
        )
        return self.rewrite_paper(paper, temperature=temperature)[
            block_text_key(bundle.table_id, bundle.block_id)
        ]

    def rewrite_paper(
        self,
        paper: PaperTextBundle,
        temperature: float = rewrite_temperature(0),
    ) -> dict[str, TextStructured]:
        """Rewrite all blocks: paper context (Call 1) then one table call each.

        Args:
            paper (PaperTextBundle): Shared paper text plus block labels/captions.
            temperature (float): Unused; Call 1/2 follow ``rewrite_temperature``.

        Returns:
            dict[str, TextStructured]: Values keyed by ``table_id::block_id``.
        """
        heuristic_by_key = self._heuristic.rewrite_paper(paper)
        self.last_call1 = None
        self.last_call2_by_table = {}
        self.last_text_origins = {}
        self.last_fidelity_failures = []
        self.last_relation_mismatches = []
        paper_payload = {
            "article_title": paper.title,
            "abstract_excerpt": paper.abstract_excerpt,
            "methods_excerpt": paper.methods_excerpt,
            "instructions": _PAPER_INSTRUCTIONS,
        }
        paper_data = self._generate(
            paper_payload,
            temperature=rewrite_temperature(0),
            response_format=PaperContextLLMResponse,
            job="rewrite_paper",
        )
        experiments = _paper_context_from_mapping(paper_data)
        n_paper_retries = 0
        while (
            _paper_context_needs_retry(paper_data, paper.title)
            and n_paper_retries < REWRITE_MAX_RETRIES
        ):
            n_paper_retries += 1
            self.n_task_retries += 1
            print(
                f"Paper task is missing for PMID={paper.pmid}. "
                f"Retrying {n_paper_retries} time(s)"
            )
            retry_payload = {
                **paper_payload,
                "instructions": (
                    _PAPER_INSTRUCTIONS.rstrip()
                    + "\n\n"
                    + _TASK_RETRY_REMINDER.strip()
                    + "\n"
                ),
                "previous_response": paper_data if isinstance(paper_data, dict) else {},
                "attempt": n_paper_retries,
            }
            paper_data = self._generate(
                retry_payload,
                temperature=rewrite_temperature(n_paper_retries),
                response_format=PaperContextLLMResponse,
                job="rewrite_paper",
            )
            experiments = _paper_context_from_mapping(paper_data)
        print(
            f"Final paper context data for PMID={paper.pmid}: \n"
            f" experiments = {experiments} \n"
            f" abbreviations = {paper_data.get('abbreviations')}"
        )
        for experiment in experiments:
            if task_copies_title(experiment["task"], paper.title):
                experiment["task"] = ""
                self.n_task_title_rejected += 1
        experiments = _assign_experiment_ids(experiments)
        source_text = "\n".join(
            [
                paper.title,
                paper.abstract_excerpt,
                paper.methods_excerpt,
                *[block.table_notes for block in paper.blocks],
            ]
        )
        abbreviations = _abbreviations_found_in_source(
            _abbreviations_from_mapping(paper_data),
            source_text,
        )

        paper_context = {
            "experiments": experiments,
            "abbreviations": abbreviations,
        }
        self.last_call1 = {
            "experiments": experiments,
            "abbreviations": abbreviations,
        }
        blocks_by_table: dict[str, list[BlockTextBundle]] = defaultdict(list)
        for block in paper.blocks:
            blocks_by_table[block.table_id].append(block)

        out: dict[str, TextStructured] = {}
        for table_id, table_blocks in blocks_by_table.items():
            table_assigned = self._rewrite_table(
                paper,
                table_id,
                table_blocks,
                paper_context,
                heuristic_by_key,
                temperature=temperature,
            )
            out.update(table_assigned)
        return _collapse_duplicate_sentences(paper, out)

    def _generate(
        self,
        payload: dict,
        *,
        temperature: float,
        response_format: type,
        job: str,
    ) -> dict:
        data = self.client.generate_json(
            system_prompt=_REWRITE_SYSTEM,
            user_prompt=json.dumps(payload),
            temperature=temperature,
            response_format=response_format,
        )
        if self.usage_meter is not None:
            self.usage_meter.add(
                getattr(self.client, "last_usage", None), job=job
            )
        if not isinstance(data, dict):
            data = {}
        return _attach_parse_status(data, self.client)

    def _rewrite_table(
        self,
        paper: PaperTextBundle,
        table_id: str,
        table_blocks: list[BlockTextBundle],
        paper_context: dict,
        heuristic_by_key: dict[str, TextStructured],
        *,
        temperature: float,
    ) -> dict[str, TextStructured]:
        caption = next(
            (block.caption or "" for block in table_blocks if block.caption),
            table_blocks[0].caption or "" if table_blocks else "",
        )
        table_notes = next(
            (block.table_notes for block in table_blocks if block.table_notes),
            "",
        )
        abbreviations = paper_context.get("abbreviations") or {}
        relations_by_block_id = {
            block.block_id: build_block_relation(block.block_labels, block.caption)
            for block in table_blocks
        }
        block_payloads: list[dict] = []
        for block_index, block in enumerate(table_blocks):
            relation = relations_by_block_id[block.block_id]
            must_include, must_not_include = relation_word_constraints(relation)
            block_payloads.append(
                {
                    "block_id": block.block_id,
                    "block_labels": block.block_labels.model_dump(),
                    "relation": relation.model_dump(),
                    "task_frame": assigned_task_frame(table_id, block_index),
                    "must_include": must_include,
                    "must_not_include": must_not_include,
                }
            )
        table_payload = {
            "table_id": table_id,
            "caption": caption,
            "table_notes": table_notes,
            "blocks": block_payloads,
            "paper_context": paper_context,
            "instructions": _TABLE_INSTRUCTIONS,
        }
        table_data = self._generate(
            table_payload,
            temperature=rewrite_temperature(0),
            response_format=TableRewriteLLMResponse,
            job="rewrite_table",
        )
        self.n_table_rewrites += 1
        experiments = paper_context.get("experiments") or []
        n_table_retries = 0
        fidelity_attempts = 0
        while n_table_retries < REWRITE_MAX_RETRIES:
            needs_text = _table_text_needs_retry(table_data, table_blocks)
            fidelity_failures = _fidelity_failures(
                table_data, table_blocks, abbreviations, relations_by_block_id
            )
            if not needs_text and (
                not fidelity_failures or fidelity_attempts >= 1
            ):
                break
            if not needs_text:
                fidelity_attempts += 1
            n_table_retries += 1
            self.n_table_name_retries += 1
            retry_payload = {
                **table_payload,
                "instructions": (
                    _TABLE_INSTRUCTIONS.rstrip()
                    + "\n\n"
                    + _TABLE_TEXT_RETRY_REMINDER.strip()
                    + "\n"
                    + _fidelity_reminder(fidelity_failures)
                ),
                "previous_response": (
                    table_data if isinstance(table_data, dict) else {}
                ),
                "attempt": n_table_retries,
            }
            table_data = self._generate(
                retry_payload,
                temperature=rewrite_temperature(n_table_retries),
                response_format=TableRewriteLLMResponse,
                job="rewrite_table",
            )
            self.n_table_rewrites += 1

        self.last_call2_by_table[table_id] = table_data

        assigned_text = _block_text_from_table_data(table_data)
        sole = _sole_experiment(experiments)
        task_name = sole.get("task", "") if sole else ""
        out: dict[str, TextStructured] = {}
        for block in table_blocks:
            key = block_text_key(block.table_id, block.block_id)
            model_sentence = assigned_text.get(block.block_id, "")
            text = model_sentence
            origin = TEXT_ORIGIN_LLM
            relation = relations_by_block_id[block.block_id]
            label_text = (
                f"{block.block_labels.outer or ''} {block.block_labels.inner or ''}"
            )
            empty_model_sentence = not model_sentence.strip()
            faithful, reason = relation_fidelity(
                text,
                relation,
                abbreviations=abbreviations,
                label_text=label_text,
            )
            if empty_model_sentence:
                text = heuristic_block_sentence(
                    task_name,
                    sole.get("stimuli", "") if sole else "",
                    _effect_from_bundle(block),
                )
                origin = TEXT_ORIGIN_HEURISTIC_EMPTY
                faithful, reason = relation_fidelity(
                    text,
                    relation,
                    abbreviations=abbreviations,
                    label_text=label_text,
                )
            if faithful and origin == TEXT_ORIGIN_LLM:
                preserved, relation_reason = relation_preserved(
                    text,
                    relation,
                    abbreviations=abbreviations,
                )
                if not preserved:
                    self.last_relation_mismatches.append(
                        {
                            "pmid": block.pmid,
                            "pmcid": block.pmcid,
                            "table_id": block.table_id,
                            "block_id": block.block_id,
                            "reason": relation_reason,
                            "text": text,
                        }
                    )
            if not faithful:
                fallback_task = task_name or _task_named_in_sentence(
                    model_sentence, experiments
                )
                fallback = literal_relation_sentence(fallback_task, relation)
                checked = model_sentence if model_sentence.strip() else text
                self.last_fidelity_failures.append(
                    {
                        "pmid": block.pmid,
                        "pmcid": block.pmcid,
                        "table_id": block.table_id,
                        "block_id": block.block_id,
                        "reason": reason,
                        "missing": fidelity_missing_fragment(
                            checked,
                            relation,
                            abbreviations=abbreviations,
                            label_text=label_text,
                        ),
                        "text": text,
                        "fallback_text": fallback,
                    }
                )
                origin = TEXT_ORIGIN_LITERAL
            structured = _structured_from_sentence(
                text, experiments=experiments
            )
            if not faithful:
                task_update = fallback_task
                stimuli_update = structured.stimuli
                if not structured.task and task_update:
                    for experiment in experiments:
                        if join_rewrite_text(experiment.get("task")) == task_update:
                            stimuli_update = join_rewrite_text(
                                experiment.get("stimuli")
                            )
                            break
                structured = structured.model_copy(
                    update={
                        "fallback_text": fallback,
                        "task": structured.task or task_update,
                        "stimuli": stimuli_update,
                    }
                )
            elif empty_model_sentence:
                structured = structured.model_copy(
                    update={
                        "fallback_text": literal_relation_sentence(
                            task_name, relation
                        )
                    }
                )
            if reject_title_as_task(structured, paper.title):
                self.n_task_title_rejected += 1
            out[key] = structured
            self.last_text_origins[key] = origin
        return out


def flatten_text(structured: TextStructured) -> str:
    return (structured.text or "").strip()


def rewrite_cache_fingerprint(*, rewriter_kind: str, model: str = "") -> str:
    """Hash of rewrite prompts, schema fields, rewriter kind, and model."""
    schema_fields = ",".join(
        list(PaperContextLLMResponse.model_fields)
        + list(TableRewriteLLMResponse.model_fields)
        + list(TextStructured.model_fields)
    )
    payload = "\n".join(
        [
            _REWRITE_SYSTEM,
            _PAPER_INSTRUCTIONS,
            _TABLE_INSTRUCTIONS,
            rewriter_kind,
            model,
            schema_fields,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rewrite_cache_path(cache_dir: Path | str, pmid: int) -> Path:
    return Path(cache_dir) / f"{int(pmid)}.json"


def _paper_rewrite_input_hash(paper: PaperTextBundle) -> str:
    payload = {
        "pmid": paper.pmid,
        "title": paper.title,
        "abstract_excerpt": paper.abstract_excerpt,
        "methods_excerpt": paper.methods_excerpt,
        "blocks": [
            {
                "table_id": block.table_id,
                "block_id": block.block_id,
                "outer": block.block_labels.outer or "",
                "inner": block.block_labels.inner or "",
                "caption": block.caption or "",
                "table_notes": block.table_notes or "",
            }
            for block in paper.blocks
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_rewrite_cache(
    path: Path | str,
    *,
    fingerprint: str,
    input_hash: str,
) -> dict[str, TextStructured] | None:
    """Load one paper's rewrite cache, or None if missing/stale/invalid."""
    cache_path = Path(path)
    if not cache_path.exists():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read rewrite cache %s; ignoring", cache_path)
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("fingerprint") != fingerprint:
        return None
    if payload.get("input_hash") != input_hash:
        return None
    raw_blocks = payload.get("blocks")
    if not isinstance(raw_blocks, dict) or not raw_blocks:
        return None
    out: dict[str, TextStructured] = {}
    try:
        for key, value in raw_blocks.items():
            out[str(key)] = TextStructured.model_validate(value)
    except ValidationError:
        logger.warning("Invalid rewrite cache payload %s; ignoring", cache_path)
        return None
    return out


def load_fidelity_failures(path: Path | str) -> list[dict]:
    """Read logged fidelity failures from a rewrite cache file.

    Args:
        path (Path | str): Per-PMID rewrite cache path.

    Returns:
        list[dict]: Failure rows. Missing or invalid files yield ``[]``.
    """
    cache_path = Path(path)
    if not cache_path.exists():
        return []
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    raw_failures = payload.get("fidelity_failures") if isinstance(payload, dict) else None
    if not isinstance(raw_failures, list):
        return []
    return [item for item in raw_failures if isinstance(item, dict)]


def load_relation_mismatches(path: Path | str) -> list[dict]:
    """Read logged relation mismatches from a rewrite cache file.

    Args:
        path (Path | str): Per-PMID rewrite cache path.

    Returns:
        list[dict]: Mismatch rows. Missing or invalid files yield ``[]``.
    """
    cache_path = Path(path)
    if not cache_path.exists():
        return []
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    raw_mismatches = (
        payload.get("relation_mismatches") if isinstance(payload, dict) else None
    )
    if not isinstance(raw_mismatches, list):
        return []
    return [item for item in raw_mismatches if isinstance(item, dict)]


def load_rewrite_text_origins(path: Path | str) -> dict[str, str]:
    """Read optional per-block rewrite origins from a cache file.

    Args:
        path (Path | str): Per-PMID rewrite cache path.

    Returns:
        dict[str, str]: ``table_id::block_id`` to ``llm`` / ``heuristic_empty``.
        Missing or invalid files yield ``{}``.
    """
    cache_path = Path(path)
    if not cache_path.exists():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    raw_origins = payload.get("text_origins") if isinstance(payload, dict) else None
    if not isinstance(raw_origins, dict):
        return {}
    origins: dict[str, str] = {}
    for key, value in raw_origins.items():
        if value in {
            TEXT_ORIGIN_LLM,
            TEXT_ORIGIN_HEURISTIC_EMPTY,
            TEXT_ORIGIN_HEURISTIC,
        }:
            origins[str(key)] = str(value)
    return origins


def save_rewrite_cache(
    path: Path | str,
    *,
    fingerprint: str,
    input_hash: str,
    pmid: int,
    blocks: dict[str, TextStructured],
    call1: dict | None = None,
    call2: dict[str, dict] | None = None,
    text_origins: dict[str, str] | None = None,
    fidelity_failures: list[dict] | None = None,
    relation_mismatches: list[dict] | None = None,
) -> Path:
    """Atomically write one paper's rewritten blocks and LLM traces."""
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": fingerprint,
        "input_hash": input_hash,
        "pmid": int(pmid),
        "call1": call1,
        "call2": call2 or {},
        "text_origins": text_origins or {},
        "fidelity_failures": fidelity_failures or [],
        "relation_mismatches": relation_mismatches or [],
        "blocks": {
            key: structured.model_dump(mode="json")
            for key, structured in blocks.items()
        },
    }
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(cache_path)
    return cache_path


def cached_rewrite_paper(
    rewriter: TextRewriter,
    paper: PaperTextBundle,
    *,
    cache_dir: Path | str,
    fingerprint: str,
    force: bool = False,
) -> tuple[dict[str, TextStructured], bool]:
    """Rewrite one paper, loading from disk unless force or the cache is stale.

    Args:
        rewriter: Heuristic or LLM rewriter.
        paper: Paper bundle to rewrite.
        cache_dir: Directory of per-PMID JSON files.
        fingerprint: Prompt/schema/model hash from ``rewrite_cache_fingerprint``.
        force: If True, ignore any existing cache. An LLM rewriter then
            overwrites the file. A heuristic rewriter never writes the cache.

    Returns:
        tuple: (structured by ``table_id::block_id``, cache_hit).
    """
    cache_path = rewrite_cache_path(cache_dir, paper.pmid)
    input_hash = _paper_rewrite_input_hash(paper)
    if not force:
        cached = load_rewrite_cache(
            cache_path, fingerprint=fingerprint, input_hash=input_hash
        )
        if cached is not None:
            if hasattr(rewriter, "last_text_origins"):
                rewriter.last_text_origins = load_rewrite_text_origins(cache_path)
            if hasattr(rewriter, "last_fidelity_failures"):
                rewriter.last_fidelity_failures = load_fidelity_failures(cache_path)
            if hasattr(rewriter, "last_relation_mismatches"):
                rewriter.last_relation_mismatches = load_relation_mismatches(
                    cache_path
                )
            return cached, True
    rewritten = rewriter.rewrite_paper(paper)
    if not isinstance(rewriter, LLMRewriter):
        return rewritten, False
    save_rewrite_cache(
        cache_path,
        fingerprint=fingerprint,
        input_hash=input_hash,
        pmid=paper.pmid,
        blocks=rewritten,
        call1=getattr(rewriter, "last_call1", None),
        call2=getattr(rewriter, "last_call2_by_table", None),
        text_origins=getattr(rewriter, "last_text_origins", None),
        fidelity_failures=getattr(rewriter, "last_fidelity_failures", None),
        relation_mismatches=getattr(rewriter, "last_relation_mismatches", None),
    )
    return rewritten, False


class CachedPaperRewrite(BaseModel):
    pmid: int
    blocks: dict[str, TextStructured]
    cache_hit: bool
    text_origins: dict[str, str] = Field(default_factory=dict)
    fidelity_failures: list[dict] = Field(default_factory=list)
    relation_mismatches: list[dict] = Field(default_factory=list)
    n_task_title_rejected: int = 0
    n_task_retries: int = 0
    n_table_rewrites: int = 0
    n_table_name_retries: int = 0
    usage_paper: dict[str, Any] = Field(default_factory=dict)
    usage_table: dict[str, Any] = Field(default_factory=dict)


def _rewriter_metrics_snapshot(rewriter: TextRewriter) -> dict:
    meter = getattr(rewriter, "usage_meter", None)
    return {
        "n_task_title_rejected": int(
            getattr(rewriter, "n_task_title_rejected", 0)
        ),
        "n_task_retries": int(getattr(rewriter, "n_task_retries", 0)),
        "n_table_rewrites": int(getattr(rewriter, "n_table_rewrites", 0)),
        "n_table_name_retries": int(
            getattr(rewriter, "n_table_name_retries", 0)
        ),
        "usage_paper": dict(meter.job("rewrite_paper")) if meter else {},
        "usage_table": dict(meter.job("rewrite_table")) if meter else {},
    }


def _metrics_delta(after: dict, before: dict) -> dict:
    out: dict = {}
    for key, value in after.items():
        previous = before.get(key)
        if isinstance(value, int) and isinstance(previous, int):
            out[key] = value - previous
        elif isinstance(value, dict) and isinstance(previous, dict):
            out[key] = {
                name: (
                    int(value.get(name, 0) or 0)
                    - int(previous.get(name, 0) or 0)
                    if name != "model"
                    else value.get(name) or previous.get(name) or ""
                )
                for name in set(value) | set(previous)
            }
        else:
            out[key] = value
    return out


def _worker_rewriter(rewriter: TextRewriter) -> TextRewriter:
    if isinstance(rewriter, LLMRewriter):
        clone = LLMRewriter(client=rewriter.client)
        clone.usage_meter = UsageMeter()
        return clone
    return rewriter


def _rewrite_one_cached_paper(
    paper: PaperTextBundle,
    rewriter: TextRewriter,
    *,
    cache_dir: Path | str,
    fingerprint: str,
    force: bool,
) -> CachedPaperRewrite:
    if isinstance(rewriter, LLMRewriter) and rewriter.usage_meter is None:
        rewriter.usage_meter = UsageMeter()
    before = _rewriter_metrics_snapshot(rewriter)
    blocks, cache_hit = cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=cache_dir,
        fingerprint=fingerprint,
        force=force,
    )
    delta = _metrics_delta(_rewriter_metrics_snapshot(rewriter), before)
    return CachedPaperRewrite(
        pmid=paper.pmid,
        blocks=blocks,
        cache_hit=cache_hit,
        text_origins=dict(getattr(rewriter, "last_text_origins", {}) or {}),
        fidelity_failures=list(getattr(rewriter, "last_fidelity_failures", []) or []),
        relation_mismatches=list(
            getattr(rewriter, "last_relation_mismatches", []) or []
        ),
        n_task_title_rejected=int(delta.get("n_task_title_rejected", 0)),
        n_task_retries=int(delta.get("n_task_retries", 0)),
        n_table_rewrites=int(delta.get("n_table_rewrites", 0)),
        n_table_name_retries=int(delta.get("n_table_name_retries", 0)),
        usage_paper=delta.get("usage_paper") or {},
        usage_table=delta.get("usage_table") or {},
    )


def rewrite_cached_papers(
    papers: list[PaperTextBundle],
    *,
    rewriter: TextRewriter,
    cache_dir: Path | str,
    fingerprint: str,
    force: bool = False,
    max_workers: int = 1,
    show_progress: bool = False,
) -> list[CachedPaperRewrite]:
    """Rewrite papers with a per-PMID cache, optionally a few in flight.

    Args:
        papers: Paper bundles in input order.
        rewriter: Shared rewriter; LLM clones share the JSON client.
        cache_dir: Directory of per-PMID JSON files.
        fingerprint: Prompt/schema/model hash.
        force: Ignore existing cache files.
        max_workers: Maximum papers in flight (Call 2 stays sequential).
        show_progress: If True, show a tqdm bar.

    Returns:
        list[CachedPaperRewrite]: One result per input paper, same order.
    """
    workers = max(1, int(max_workers))
    progress = None
    if show_progress:
        from tqdm import tqdm

        progress = tqdm(total=len(papers), desc="Rewriting papers")

    def _set_progress_pmid(pmid: int) -> None:
        if progress is None:
            return
        progress.set_postfix(pmid=str(pmid), refresh=True)

    def _advance_progress(pmid: int) -> None:
        _set_progress_pmid(pmid)
        if progress is not None:
            progress.update(1)

    try:
        if workers == 1:
            out: list[CachedPaperRewrite] = []
            for paper in papers:
                _set_progress_pmid(paper.pmid)
                out.append(
                    _rewrite_one_cached_paper(
                        paper,
                        rewriter,
                        cache_dir=cache_dir,
                        fingerprint=fingerprint,
                        force=force,
                    )
                )
                _advance_progress(paper.pmid)
            return out

        results: list[CachedPaperRewrite | None] = [None] * len(papers)

        def job(
            index: int, paper: PaperTextBundle
        ) -> tuple[int, CachedPaperRewrite]:
            _set_progress_pmid(paper.pmid)
            worker = _worker_rewriter(rewriter)
            return index, _rewrite_one_cached_paper(
                paper,
                worker,
                cache_dir=cache_dir,
                fingerprint=fingerprint,
                force=force,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(job, index, paper)
                for index, paper in enumerate(papers)
            ]
            for future in as_completed(futures):
                index, result = future.result()
                results[index] = result
                _advance_progress(result.pmid)
        return [item for item in results if item is not None]
    finally:
        if progress is not None:
            progress.close()


def get_rewriter(provider: str = "heuristic") -> TextRewriter:
    if provider in {"gemini", "locally", "local", "openai"}:
        mapped = "locally" if provider in {"locally", "local", "openai"} else "gemini"
        return LLMRewriter(provider=mapped)
    return HeuristicRewriter()
