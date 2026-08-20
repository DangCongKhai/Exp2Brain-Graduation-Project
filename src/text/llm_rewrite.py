"""LLM rewrite layer with a deterministic fallback rewriter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

from src.ai.base import JSONClient
from src.schemas import BlockTextBundle, TextStructured
from src.tables.coords import normalize_text

_COORD_TRIPLET = re.compile(
    r"[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?\s*[,;]\s*[-+]?\d+(?:\.\d+)?"
)

_REWRITE_SYSTEM = (
    "You rewrite neuroimaging paper context into task-level text. "
    "Return JSON only with keys task_description, contrast_description, "
    "modalities, and population. No markdown fences or commentary."
)

_REWRITE_INSTRUCTIONS = (
    "Write a concise task/contrast description for an fMRI study. "
    "Do NOT mention brain regions, coordinates, BA, clusters, voxels, "
    "t-values, or p-values. Do not invent stimuli. Expand abbreviations "
    "using methods context. "
    "modalities must be a list of strings (usually [\"fMRI\"]). "
    "population is a short string (or empty if unknown)."
)


class TextRewriter(Protocol):
    def rewrite(self, bundle: BlockTextBundle) -> TextStructured: ...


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


class HeuristicRewriter:
    """Deterministic rewriter used when no LLM API is configured."""

    def rewrite(self, bundle: BlockTextBundle) -> TextStructured:
        labels = bundle.block_labels
        parts = []
        if labels.outer:
            parts.append(normalize_text(labels.outer))
        if labels.inner:
            parts.append(normalize_text(labels.inner))
        contrast = " / ".join(parts) if parts else "main experimental contrast"

        methods = normalize_text(bundle.methods_excerpt)
        methods_short = methods[:500]
        caption = normalize_text(bundle.caption or "")[:300]

        task_bits = []
        if bundle.title:
            task_bits.append(bundle.title.strip())
        if caption:
            task_bits.append(caption)
        if methods_short:
            task_bits.append(methods_short)
        task_description = " ".join(task_bits)
        task_description = re.sub(r"\s+", " ", task_description).strip()
        if not task_description:
            task_description = (
                f"fMRI experiment examining the contrast {contrast}."
            )

        return TextStructured(
            task_description=task_description[:800],
            contrast_description=contrast,
            modalities=["fMRI"],
            population="",
        )


class LLMRewriter:
    """Task/contrast rewrite via Gemini or a local OpenAI-compatible server."""

    def __init__(
        self,
        client: JSONClient | None = None,
        provider: str = "gemini",
    ) -> None:
        from src.ai import get_json_client

        self.client = client or get_json_client(provider)

    def rewrite(
        self,
        bundle: BlockTextBundle,
        temperature: float = 1.0,
    ) -> TextStructured:
        """Rewrite block context into structured task/contrast JSON.

        Args:
            bundle (BlockTextBundle): Caption, labels, and paper excerpts.
            temperature (float): Sampling temperature for the LLM call.

        Returns:
            TextStructured: Parsed fields; missing keys become empty defaults
            when the model returns partial JSON (soft fallback).
        """
        payload = {
            "caption": bundle.caption,
            "block_labels": bundle.block_labels.model_dump(),
            "methods_excerpt": bundle.methods_excerpt[:4000],
            "results_excerpt": bundle.results_excerpt[:500],
            "title": bundle.title,
            "abstract_excerpt": bundle.abstract_excerpt[:500],
            "instructions": _REWRITE_INSTRUCTIONS,
        }
        data = self.client.generate_json(
            system_prompt=_REWRITE_SYSTEM,
            user_prompt=json.dumps(payload),
            temperature=temperature,
            response_format=TextStructured,
        )
        return TextStructured(
            task_description=str(data.get("task_description", "")),
            contrast_description=str(data.get("contrast_description", "")),
            modalities=list(data.get("modalities") or ["fMRI"]),
            population=str(data.get("population", "")),
        )


def flatten_text(structured: TextStructured) -> str:
    return (
        f"{structured.task_description} Contrast: {structured.contrast_description}."
    ).strip()


def get_rewriter(provider: str = "heuristic") -> TextRewriter:
    if provider in {"gemini", "locally", "local", "openai"}:
        mapped = "locally" if provider in {"locally", "local", "openai"} else "gemini"
        return LLMRewriter(provider=mapped)
    return HeuristicRewriter()
