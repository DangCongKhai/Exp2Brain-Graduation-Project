"""LLM rewrite layer with a deterministic fallback rewriter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

from src.ai.base import JSONClient, UsageMeter
from src.schemas import (
    BlockTextBundle,
    EffectType,
    PaperRewriteLLMResponse,
    PaperTextBundle,
    TextStructured,
    join_rewrite_text,
)
from src.tables.chrome import is_chrome_label
from src.tables.coords import normalize_text

_COORD_TRIPLET = re.compile(
    r"[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?"
)

_REWRITE_SYSTEM = """\
You rewrite neuroimaging paper context into task-level text.
Return JSON only. No markdown fences or commentary.
"""

_REWRITE_INSTRUCTIONS = """\
Write structured text for an fMRI study.

Do NOT mention brain regions, coordinates, BA, clusters, voxels, t-values, or p-values.
Do not invent stimuli. Expand abbreviations using methods context.

task:
- a short paradigm name from methods, not a paper title
- must not name brain regions
- never copy article_title into task

subjects and stimuli:
- shared across the paper; use methods only
- must be plain strings, never JSON arrays

experimental_effect is the map being reported:
- A > B, A vs B
- 'main effect of <factor> (<levels>)'
- vs rest/baseline
- a correlation, an interaction, or a conjunction

effect_type:
- Set effect_type yourself from the block labels and caption; do not leave it empty
* `contrast`: Direct comparison between two active conditions. (e.g., A > B, A vs B, A minus B)
* `vs_baseline`: Active condition compared to a passive state. (e.g., vs rest, baseline, fixation)
* `main_effect`: Overall impact of a factor, averaging all sub-levels. (e.g., main effect of task)
* `interaction`: The effect of one factor depends on another factor. (e.g., Group × Condition)
* `parametric`: Continuous scaling, relationship, or seed tracking. (e.g., correlation, regression, parametric, connectivity)
* `conjunction`: Shared voxels active across multiple tests. (e.g., conjunction, intersection, ∩)
* `other`: Statistical maps that do not fit any category above.

If a caption is a prose sentence such as 'Summary of results for the contrast X in Y', extract X only.
Drop table ids, letters, Z/p/k/FWE.

group_comparison is who the map is from (patient vs controls) if that is not already fully in subjects; else empty.

Leave a field empty rather than guessing.

modalities must be a list of strings (usually ["fMRI"]).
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


def quality_ok(text: str, lexicon: set[str]) -> tuple[bool, str]:
    if len(text.strip()) < 20:
        return False, "too_short"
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


def _structured_from_mapping(
    data: dict,
    *,
    fallback: TextStructured | None = None,
) -> TextStructured:
    fallback = fallback or TextStructured()
    effect = join_rewrite_text(
        data.get("experimental_effect")
        or data.get("experimental_contrast")
        or fallback.experimental_effect
    )
    return TextStructured(
        task=join_rewrite_text(data.get("task") or fallback.task),
        subjects=join_rewrite_text(data.get("subjects") or fallback.subjects),
        stimuli=join_rewrite_text(data.get("stimuli") or fallback.stimuli),
        experimental_effect=effect,
        effect_type=_parse_effect_type(data.get("effect_type"), EffectType.OTHER),
        group_comparison=join_rewrite_text(
            data.get("group_comparison") or fallback.group_comparison
        ),
        modalities=list(data.get("modalities") or fallback.modalities or ["fMRI"]),
    )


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
            modalities=["fMRI"],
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
        """Rewrite all blocks in one paper with shared task/subjects/stimuli.

        Args:
            paper (PaperTextBundle): Shared paper text plus block labels/captions.
            temperature (float): Sampling temperature for the LLM call.

        Returns:
            dict[str, TextStructured]: Values keyed by ``table_id::block_id``.
        """
        heuristic_by_key = self._heuristic.rewrite_paper(paper)
        inventory = []
        for block in paper.blocks:
            inventory.append(
                {
                    "table_id": block.table_id,
                    "block_id": block.block_id,
                    "block_labels": block.block_labels.model_dump(),
                    "caption": block.caption,
                }
            )
        payload = {
            "article_title": paper.title,
            "abstract_excerpt": paper.abstract_excerpt[:500],
            "methods_excerpt": paper.methods_excerpt[:4000],
            "blocks": inventory,
            "instructions": _REWRITE_INSTRUCTIONS,
        }
        data = self.client.generate_json(
            system_prompt=_REWRITE_SYSTEM,
            user_prompt=json.dumps(payload),
            temperature=temperature,
            response_format=PaperRewriteLLMResponse,
        )
        if self.usage_meter is not None:
            self.usage_meter.add(
                getattr(self.client, "last_usage", None), job="rewrite"
            )
        shared = {
            "task": join_rewrite_text(data.get("task", "")),
            "subjects": join_rewrite_text(data.get("subjects", "")),
            "stimuli": join_rewrite_text(data.get("stimuli", "")),
            "modalities": data.get("modalities") or ["fMRI"],
        }
        assigned: dict[str, TextStructured] = {}
        for item in data.get("blocks") or []:
            if not isinstance(item, dict):
                continue
            table_id = str(item.get("table_id") or "")
            block_id = str(item.get("block_id") or "")
            if not table_id or not block_id:
                continue
            key = block_text_key(table_id, block_id)
            assigned[key] = _structured_from_mapping(
                {**shared, **item},
                fallback=heuristic_by_key.get(key),
            )

        out: dict[str, TextStructured] = {}
        for block in paper.blocks:
            key = block_text_key(block.table_id, block.block_id)
            structured = assigned.get(key) or heuristic_by_key[key]
            if not structured.task:
                structured.task = join_rewrite_text(
                    shared["task"] or heuristic_by_key[key].task
                )
            if not structured.subjects:
                structured.subjects = join_rewrite_text(shared["subjects"] or "")
            if not structured.stimuli:
                structured.stimuli = join_rewrite_text(shared["stimuli"] or "")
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


def get_rewriter(provider: str = "heuristic") -> TextRewriter:
    if provider in {"gemini", "locally", "local", "openai"}:
        mapped = "locally" if provider in {"locally", "local", "openai"} else "gemini"
        return LLMRewriter(provider=mapped)
    return HeuristicRewriter()
