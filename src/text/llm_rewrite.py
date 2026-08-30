"""LLM rewrite layer with a deterministic fallback rewriter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

from src.ai.base import JSONClient
from src.schemas import BlockTextBundle, PaperTextBundle, TextStructured
from src.tables.chrome import is_chrome_label
from src.tables.coords import normalize_text

_COORD_TRIPLET = re.compile(
    r"[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?"
)

_REWRITE_SYSTEM = (
    "You rewrite neuroimaging paper context into task-level text. "
    "Return JSON only. No markdown fences or commentary."
)

_REWRITE_INSTRUCTIONS = (
    "Write structured text for an fMRI study. "
    "Do NOT mention brain regions, coordinates, BA, clusters, voxels, "
    "t-values, or p-values. Do not invent stimuli. Expand abbreviations "
    "using methods context. "
    "task, subjects, and stimuli are shared across the paper. "
    "experimental_contrast is the task/condition comparison for that block. "
    "group_comparison is a patient/control or similar grouping if present, "
    "else empty. Leave a field empty rather than guessing. "
    "modalities must be a list of strings (usually [\"fMRI\"])."
)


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


def _contrast_from_bundle(bundle: BlockTextBundle) -> str:
    labels = bundle.block_labels
    parts: list[str] = []
    if labels.outer and not is_chrome_label(labels.outer):
        parts.append(normalize_text(labels.outer))
    if labels.inner and not is_chrome_label(labels.inner):
        parts.append(normalize_text(labels.inner))
    if parts:
        return " / ".join(parts)
    return normalize_text(bundle.caption or "")


def _structured_from_mapping(
    data: dict,
    *,
    fallback: TextStructured | None = None,
) -> TextStructured:
    fallback = fallback or TextStructured()
    return TextStructured(
        task=str(data.get("task") or fallback.task),
        subjects=str(data.get("subjects") or fallback.subjects),
        stimuli=str(data.get("stimuli") or fallback.stimuli),
        experimental_contrast=str(
            data.get("experimental_contrast") or fallback.experimental_contrast
        ),
        group_comparison=str(
            data.get("group_comparison") or fallback.group_comparison
        ),
        modalities=list(data.get("modalities") or fallback.modalities or ["fMRI"]),
    )


class HeuristicRewriter:
    """Deterministic rewriter used when no LLM API is configured."""

    def rewrite(self, bundle: BlockTextBundle) -> TextStructured:
        return TextStructured(
            task="",
            subjects="",
            stimuli="",
            experimental_contrast=_contrast_from_bundle(bundle),
            group_comparison="",
            modalities=["fMRI"],
        )

    def rewrite_paper(self, paper: PaperTextBundle) -> dict[str, TextStructured]:
        task = normalize_text(paper.title)
        out: dict[str, TextStructured] = {}
        for block in paper.blocks:
            structured = self.rewrite(block)
            structured.task = task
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

    def rewrite(
        self,
        bundle: BlockTextBundle,
        temperature: float = 1.0,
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
        temperature: float = 1.0,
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
            "title": paper.title,
            "abstract_excerpt": paper.abstract_excerpt[:500],
            "methods_excerpt": paper.methods_excerpt[:4000],
            "blocks": inventory,
            "instructions": _REWRITE_INSTRUCTIONS,
        }
        data = self.client.generate_json(
            system_prompt=_REWRITE_SYSTEM,
            user_prompt=json.dumps(payload),
            temperature=temperature,
        )
        shared = {
            "task": data.get("task", ""),
            "subjects": data.get("subjects", ""),
            "stimuli": data.get("stimuli", ""),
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
                structured.task = str(shared["task"] or heuristic_by_key[key].task)
            if not structured.subjects:
                structured.subjects = str(shared["subjects"] or "")
            if not structured.stimuli:
                structured.stimuli = str(shared["stimuli"] or "")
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
    if structured.experimental_contrast:
        lines.append(f"Experimental contrast: {structured.experimental_contrast}")
    if structured.group_comparison:
        lines.append(f"Group comparison: {structured.group_comparison}")
    return "\n".join(lines).strip()


def get_rewriter(provider: str = "heuristic") -> TextRewriter:
    if provider in {"gemini", "locally", "local", "openai"}:
        mapped = "locally" if provider in {"locally", "local", "openai"} else "gemini"
        return LLMRewriter(provider=mapped)
    return HeuristicRewriter()
