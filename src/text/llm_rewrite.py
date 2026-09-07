"""LLM rewrite layer with a deterministic fallback rewriter."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from src.ai.base import JSONClient, UsageMeter
from src.schemas import (
    BlockTextBundle,
    EffectType,
    PaperContextLLMResponse,
    PaperTextBundle,
    TableRewriteLLMResponse,
    TextStructured,
    join_rewrite_text,
)
from src.tables.chrome import is_chrome_label
from src.tables.coords import normalize_text

logger = logging.getLogger(__name__)

_COORD_TRIPLET = re.compile(
    r"[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?"
)

_REWRITE_SYSTEM = """\
You rewrite neuroimaging paper context into task-level text.
Return JSON only. No markdown fences or commentary.
"""

_PAPER_INSTRUCTIONS = """\
Extract the shared experiment context from methods. Return JSON only.

Do NOT mention brain regions, coordinates, BA, clusters, voxels, t-values, or p-values.
Do not invent stimuli.

Expand abbreviations using methods context. If you cannot expand an abbreviation, keep the acronym; do not drop the field and do not invent an expansion.

subjects: one short clause (about 20 words or fewer): who was scanned and grouping only.
Do not copy inclusion criteria, BMI cutoffs, handedness, smoking, medication, or questionnaire scores.
A plain string, never a JSON array.

experiments: a list of paradigms run or synthesized in THIS paper. Always a list.
Do not copy included-study task lists from a literature-review or ALE catalog table.
If methods are a meta-analysis, ALE, GingerALE, or "we reviewed N studies", emit exactly one experiment:
- task: a short umbrella name (e.g. creative cognition ALE meta-analysis)
- stimuli: empty unless this paper itself presented stimuli
Peak-table subset names (combination vs generation, verbal vs non-verbal) are map identities, not separate experiments.

Each item:
- task: a short paradigm name from methods, not a paper title, must not name brain regions, never copy article_title
- stimuli: plain string, never a JSON array; empty if unknown

Leave stimuli empty rather than inventing. Do not blank a real unexpanded abbreviation.
"""

_TABLE_INSTRUCTIONS = """\
Rewrite peak-table maps. Return JSON only. Do not write task, subjects, or stimuli.

Do NOT mention brain regions, coordinates, BA, clusters, voxels, t-values, or p-values.

Expand abbreviations using paper_context and table_notes when possible. If you cannot expand, keep the acronym (e.g. CPI < HC). Do not blank experimental_effect.

experiment_id: pick exactly one id from paper_context.experiments.
If there is only one experiment, use that id.
If the table is resting-state or a localizer, pick the experiment whose task matches rest or localizer.

experimental_effect is the map identity that only contains the following information:
- A > B, A vs B
- 'main effect of <factor> (<levels>)'
- vs rest/baseline
- a correlation, an interaction, or a conjunction
- an ALE / meta-analysis subset or contrast (e.g. combination vs baseline, verbal vs non-verbal)
- **DO NOT INCLUDE IRRELVANT INFORMATION such as ANOVA, p-values, etc.**

If a caption is a prose sentence such as 'Summary of results for the contrast X in Y', extract X only.
Drop table ids, letters, Z/p/k/FWE, and caption prose such as 'brain regions with stronger activation' or 'Locations of clusters with significant ALE values'.
For ALE / meta-analysis tables, experimental_effect is the subset or contrast, not a source paper's task from an included-studies table.
Frequency-band labels such as slow-5 are modifiers, not the effect; keep the group or condition contrast.

table_notes: use for abbreviation expansion only; ignore p/k/FWE and other stats footnotes.

effect_type: set from the block labels and caption; do not leave it empty
* `contrast`: Direct comparison between two active conditions. (e.g., A > B, A vs B, A minus B)
* `vs_baseline`: Active condition compared to a passive state. (e.g., vs rest, baseline, fixation)
* `main_effect`: Overall impact of a factor, averaging all sub-levels. (e.g., main effect of task)
* `interaction`: The effect of one factor depends on another factor. (e.g., Group × Condition)
* `parametric`: Continuous scaling, relationship, or seed tracking. (e.g., correlation, regression, parametric, connectivity)
* `conjunction`: Shared voxels active across multiple tests. (e.g., conjunction, intersection, ∩)
* `other`: Statistical maps that do not fit any category above.

group_comparison is who the map is from (patient vs controls) if that is not already fully in subjects; else empty.

Leave a field empty rather than inventing a map. Do not blank a real unexpanded abbreviation.
"""

_TASK_RETRY_REMINDER = """\
task is required. Write a short paradigm name from methods only.
Never copy article_title into task. Do not leave task empty.
Each experiments item must have a non-empty task.
Do not copy included-study task lists. A meta-analysis needs one umbrella task, not one item per source paper.
"""

_TABLE_EXPERIMENT_RETRY_REMINDER = """\
experiment_id is required. Pick exactly one id from paper_context.experiments.
Do not invent a task string.
"""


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
    if _COORD_TRIPLET.search(text):
        return True
    for term in lexicon:
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            return True
    return False


def quality_ok(
    structured: TextStructured,
    lexicon: set[str],
    *,
    require_task: bool = False,
) -> tuple[bool, str]:
    """Return whether flattened experiment text is usable.

    Args:
        structured (TextStructured): Slots that will be flattened for training.
        lexicon (set[str]): Anatomy terms used for leakage detection.
        require_task (bool): If True, blank task is rejected (LLM rewrite path).

    Returns:
        tuple[bool, str]: ``(ok, reason)`` where reason is ``ok`` or a reject code.
    """
    if require_task and not structured.task.strip():
        return False, "missing_task"
    text = flatten_text(structured)
    if not text.strip():
        return False, "empty"
    if len(text.split()) > 512:
        return False, "too_long"
    if has_region_leakage(text, lexicon):
        return False, "region_leakage"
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


def clean_contrast_caption(text: str) -> str:
    """Pull A > B or a main-effect phrase out of a results-caption sentence."""
    raw = normalize_text(text)
    if not raw:
        return ""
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


_MAIN_EFFECT_PHRASE = re.compile(r"(?i)\bmain effect of\b")
_PARAMETRIC_PHRASE = re.compile(r"(?i)\b(correlation|regression|parametric)\b")
_VS_BASELINE_PHRASE = re.compile(
    r"(?i)\b(?:vs\.?|versus)\s+(?:rest|baseline|fixation)\b"
)
_INTERACTION_PHRASE = re.compile(r"(?i)\binteraction\b|(?<=\s)[×x](?=\s)")
_CONJUNCTION_PHRASE = re.compile(r"(?i)\bconjunction\b|∩")
_CONTRAST_OPERATOR = re.compile(
    r"(?:>|<|≥|≤|>=|<=|vs\.?|versus|\bminus\b)", re.I
)


def infer_effect_type(text: str) -> EffectType:
    """Guess effect_type from a label or cleaned caption."""
    raw = normalize_text(text)
    if not raw:
        return EffectType.OTHER
    if _MAIN_EFFECT_PHRASE.search(raw):
        return EffectType.MAIN_EFFECT
    if _PARAMETRIC_PHRASE.search(raw):
        return EffectType.PARAMETRIC
    if _VS_BASELINE_PHRASE.search(raw):
        return EffectType.VS_BASELINE
    if _INTERACTION_PHRASE.search(raw):
        return EffectType.INTERACTION
    if _CONJUNCTION_PHRASE.search(raw):
        return EffectType.CONJUNCTION
    if _CONTRAST_OPERATOR.search(raw):
        return EffectType.CONTRAST
    return EffectType.OTHER


def _parse_effect_type(value: object, fallback: EffectType) -> EffectType:
    if isinstance(value, EffectType):
        return value
    raw = str(value or "").strip().lower()
    if not raw:
        return fallback
    try:
        return EffectType(raw)
    except ValueError:
        return fallback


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


def _paper_context_from_mapping(
    data: dict,
) -> tuple[str, list[dict]]:
    subjects = join_rewrite_text(data.get("subjects"))
    experiments: list[dict] = []
    for item in data.get("experiments") or []:
        if not isinstance(item, dict):
            continue
        experiments.append(
            {
                "task": join_rewrite_text(item.get("task")),
                "stimuli": join_rewrite_text(item.get("stimuli")),
            }
        )
    return subjects, experiments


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


def _lookup_experiment(experiments: list[dict], experiment_id: str) -> dict | None:
    key = join_rewrite_text(experiment_id).lower()
    if key:
        for experiment in experiments:
            if join_rewrite_text(experiment.get("experiment_id")).lower() == key:
                return experiment
    if len(experiments) == 1:
        return experiments[0]
    return None


class HeuristicRewriter:
    """Deterministic rewriter used when no LLM API is configured."""

    def __init__(self) -> None:
        self.n_task_title_rejected = 0

    def rewrite(self, bundle: BlockTextBundle) -> TextStructured:
        effect = _effect_from_bundle(bundle)
        return TextStructured(
            task="",
            subjects="",
            stimuli="",
            experimental_effect=effect,
            effect_type=infer_effect_type(effect),
            group_comparison="",
        )

    def rewrite_paper(self, paper: PaperTextBundle) -> dict[str, TextStructured]:
        out: dict[str, TextStructured] = {}
        for block in paper.blocks:
            structured = self.rewrite(block)
            if reject_title_as_task(structured, paper.title):
                self.n_task_title_rejected += 1
            out[block_text_key(block.table_id, block.block_id)] = structured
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

    def rewrite(
        self,
        bundle: BlockTextBundle,
        temperature: float = 0.0,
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
        temperature: float = 0.0,
    ) -> dict[str, TextStructured]:
        """Rewrite all blocks: paper context (Call 1) then one table call each.

        Args:
            paper (PaperTextBundle): Shared paper text plus block labels/captions.
            temperature (float): Sampling temperature for the LLM call.

        Returns:
            dict[str, TextStructured]: Values keyed by ``table_id::block_id``.
        """
        heuristic_by_key = self._heuristic.rewrite_paper(paper)
        self.last_call1 = None
        self.last_call2_by_table = {}
        paper_payload = {
            "article_title": paper.title,
            "abstract_excerpt": paper.abstract_excerpt[:500],
            "methods_excerpt": paper.methods_excerpt[:4000],
            "instructions": _PAPER_INSTRUCTIONS,
        }
        paper_data = self._generate(
            paper_payload,
            temperature=temperature,
            response_format=PaperContextLLMResponse,
            job="rewrite_paper",
        )
        print(f"Paper data for PMID={paper.pmid}: {paper_data}")
        subjects, experiments = _paper_context_from_mapping(paper_data)
        if _paper_tasks_missing(experiments, paper.title):
            self.n_task_retries += 1
            retry_payload = {
                **paper_payload,
                "instructions": (
                    _PAPER_INSTRUCTIONS.rstrip()
                    + "\n\n"
                    + _TASK_RETRY_REMINDER.strip()
                    + "\n"
                ),
            }
            paper_data = self._generate(
                retry_payload,
                temperature=temperature,
                response_format=PaperContextLLMResponse,
                job="rewrite_paper",
            )
            subjects, experiments = _paper_context_from_mapping(paper_data)
        for experiment in experiments:
            if task_copies_title(experiment["task"], paper.title):
                experiment["task"] = ""
                self.n_task_title_rejected += 1
        experiments = _assign_experiment_ids(experiments)

        paper_context = {
            "subjects": subjects,
            "experiments": experiments,
        }
        self.last_call1 = {
            "subjects": subjects,
            "experiments": experiments,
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
            logger.info(f"Table assigned for PMID={paper.pmid}, : {table_assigned}")
            out.update(table_assigned)
        return out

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
        print("Data: ", data)
        if self.usage_meter is not None:
            self.usage_meter.add(
                getattr(self.client, "last_usage", None), job=job
            )
        return data if isinstance(data, dict) else {}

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
        table_payload = {
            "table_id": table_id,
            "caption": caption,
            "table_notes": table_notes,
            "blocks": [
                {
                    "block_id": block.block_id,
                    "block_labels": block.block_labels.model_dump(),
                }
                for block in table_blocks
            ],
            "paper_context": paper_context,
            "instructions": _TABLE_INSTRUCTIONS,
        }
        table_data = self._generate(
            table_payload,
            temperature=temperature,
            response_format=TableRewriteLLMResponse,
            job="rewrite_table",
        )
        self.n_table_rewrites += 1
        experiments = paper_context.get("experiments") or []
        table_name = join_rewrite_text(table_data.get("experiment_id"))
        if len(experiments) > 1 and _lookup_experiment(experiments, table_name) is None:
            self.n_table_name_retries += 1
            retry_payload = {
                **table_payload,
                "instructions": (
                    _TABLE_INSTRUCTIONS.rstrip()
                    + "\n\n"
                    + _TABLE_EXPERIMENT_RETRY_REMINDER.strip()
                    + "\n"
                ),
            }
            table_data = self._generate(
                retry_payload,
                temperature=temperature,
                response_format=TableRewriteLLMResponse,
                job="rewrite_table",
            )
            self.n_table_rewrites += 1
            table_name = join_rewrite_text(table_data.get("experiment_id"))

        self.last_call2_by_table[table_id] = table_data

        assigned_items: dict[str, dict] = {}
        for item in table_data.get("blocks") or []:
            if not isinstance(item, dict):
                continue
            block_id = str(item.get("block_id") or "")
            if not block_id:
                continue
            assigned_items[block_id] = item

        out: dict[str, TextStructured] = {}
        subjects = join_rewrite_text(paper_context.get("subjects"))
        for block in table_blocks:
            key = block_text_key(block.table_id, block.block_id)
            item = assigned_items.get(block.block_id) or {}
            leaf_name = join_rewrite_text(item.get("experiment_id")) or table_name
            experiment = _lookup_experiment(experiments, leaf_name)
            heuristic = heuristic_by_key[key]
            structured = TextStructured(
                task=experiment["task"] if experiment else "",
                subjects=subjects,
                stimuli=experiment["stimuli"] if experiment else "",
                experimental_effect=join_rewrite_text(
                    item.get("experimental_effect") or heuristic.experimental_effect
                ), # Labels or captions from heuristic writer as fallback
                effect_type=_parse_effect_type(
                    item.get("effect_type"), EffectType.OTHER
                ),
                group_comparison=join_rewrite_text(
                    item.get("group_comparison") or heuristic.group_comparison
                ),
            )
            if reject_title_as_task(structured, paper.title):
                self.n_task_title_rejected += 1
            out[key] = structured
        return out


def flatten_text(structured: TextStructured) -> str:
    lines: list[str] = []
    if structured.task:
        lines.append(f"Task: {structured.task}")
    if structured.subjects:
        lines.append(f"Subjects: {structured.subjects}")
    if structured.stimuli:
        lines.append(f"Stimuli: {structured.stimuli}")
    if structured.experimental_effect:
        lines.append(f"Experimental effect: {structured.experimental_effect}")
    if structured.group_comparison:
        lines.append(f"Group comparison: {structured.group_comparison}")
    return "\n".join(lines).strip()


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


def save_rewrite_cache(
    path: Path | str,
    *,
    fingerprint: str,
    input_hash: str,
    pmid: int,
    blocks: dict[str, TextStructured],
    call1: dict | None = None,
    call2: dict[str, dict] | None = None,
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
        force: If True, ignore any existing cache and overwrite it.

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
            return cached, True
    rewritten = rewriter.rewrite_paper(paper)
    save_rewrite_cache(
        cache_path,
        fingerprint=fingerprint,
        input_hash=input_hash,
        pmid=paper.pmid,
        blocks=rewritten,
        call1=getattr(rewriter, "last_call1", None),
        call2=getattr(rewriter, "last_call2_by_table", None),
    )
    return rewritten, False


@dataclass
class CachedPaperRewrite:
    pmid: int
    blocks: dict[str, TextStructured]
    cache_hit: bool
    n_task_title_rejected: int = 0
    n_task_retries: int = 0
    n_table_rewrites: int = 0
    n_table_name_retries: int = 0
    usage_paper: dict | None = None
    usage_table: dict | None = None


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
