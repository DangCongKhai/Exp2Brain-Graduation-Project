"""Shared data models for the experiment-block pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class TableMode(str, Enum):
    """How map-identity labels are laid out in the table HTML."""

    SINGLE_MAP = "single_map"
    # Full-width banner rows (large colspan) — formerly section_rows_only
    LABEL_SPANS_COL = "label_spans_col"
    # Label column with rowspan and/or empty-cell carry-forward
    LABEL_SPANS_ROW = "label_spans_row"
    # Outer + inner labels (nested banners, or banner + span column)
    TWO_LEVEL = "two_level"
    # Leaf identity comes from header parents of each xyz column group
    HEADERS_LABEL = "headers_label"


class ValidationStatus(str, Enum):
    EXACT_MATCH = "exact_match" # Same set of peaks
    SUPERSET = "superset" # More peaks than the reference
    SUBSET = "subset" # Less peaks than the reference
    MISMATCH = "mismatch" # Different set of peaks
    NO_COORDS_PARSED = "no_coords_parsed" # No peaks parsed
    NO_TABLE_IN_XML = "no_table_in_xml" # No table in XML
    NO_FULLTEXT = "no_fulltext" # No fulltext
    PARSE_FAILED = "parse_failed"


class TableSectionRole(str, Enum):
    OUTER = "outer"
    INNER = "inner"
    ALIAS = "alias"
    NOTE = "note"


class TableSectionHint(BaseModel):
    row: int
    role: TableSectionRole
    label: str = ""


class ComparisonLabelHint(BaseModel):
    """Contrast label that starts at a body row and carries forward."""

    row: int
    label: str = ""


class TableStructureLLMResponse(BaseModel):
    """JSON shape requested from the table-structure LLM (no internal fields)."""

    mode: TableMode | None = None
    comparison_cols: list[int] = Field(default_factory=list)
    xyz_groups: list[list[int]] = Field(default_factory=list)
    section_rows: list[TableSectionHint] = Field(default_factory=list)
    comparison_labels: list[ComparisonLabelHint] = Field(default_factory=list)


class TableStructureHint(BaseModel):
    """Optional LLM/heuristic overlay for parse_table_element."""

    mode: TableMode | None = None
    comparison_cols: list[int] = Field(default_factory=list)
    has_comparison_cols: bool = False
    xyz_groups: list[list[int]] = Field(default_factory=list)
    section_rows: list[TableSectionHint] = Field(default_factory=list)
    comparison_labels: list[ComparisonLabelHint] = Field(default_factory=list)
    source: str = "heuristic" 

class BlockLabels(BaseModel):
    outer: str | None = None
    inner: str | None = None


class LeafBlock(BaseModel):
    block_id: str
    labels: BlockLabels
    coordinates: list[tuple[float, float, float]] = Field(default_factory=list)

    def coord_set(self) -> set[tuple[float, float, float]]:
        return set(self.coordinates)


class ParsedTable(BaseModel):
    table_id: str
    table_label: str | None = None
    caption: str | None = None
    table_notes: str = ""
    mode: TableMode
    comparison_cols: list[int] = Field(default_factory=list)
    xyz_groups: list[tuple[int, int, int]] = Field(default_factory=list)
    coordinate_space: str = "unknown"
    blocks: list[LeafBlock] = Field(default_factory=list)
    row_trace: list[dict[str, Any]] = Field(default_factory=list)
    structure_source: str = "heuristic"

    def union_coords(self) -> set[tuple[float, float, float]]:
        out: set[tuple[float, float, float]] = set()
        for block in self.blocks:
            out |= block.coord_set()
        return out


class BlockTextBundle(BaseModel):
    pmid: int
    pmcid: int
    table_id: str
    block_id: str
    block_labels: BlockLabels
    caption: str | None = None
    table_notes: str = ""


class PaperTextBundle(BaseModel):
    """Shared paper context plus the blocks to write text for."""

    pmid: int
    pmcid: int
    title: str = ""
    abstract_excerpt: str = ""
    methods_excerpt: str = ""
    blocks: list[BlockTextBundle] = Field(default_factory=list)


class EffectType(str, Enum):
    CONTRAST = "contrast"
    MAIN_EFFECT = "main_effect"
    VS_BASELINE = "vs_baseline"
    INTERACTION = "interaction"
    PARAMETRIC = "parametric"
    CONJUNCTION = "conjunction"
    OTHER = "other"


def join_rewrite_text(value: Any) -> str:
    """Flatten LLM text slots that sometimes arrive as lists."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [join_rewrite_text(item) for item in value]
        return ", ".join(part for part in parts if part)
    return str(value).strip()


class TextStructured(BaseModel):
    task: str = ""
    subjects: str = ""
    stimuli: str = ""
    experimental_effect: str = ""
    effect_type: EffectType = EffectType.OTHER
    group_comparison: str = ""
    modalities: list[str] = Field(default_factory=lambda: ["fMRI"])


class PaperExperimentLLM(BaseModel):
    """One paradigm extracted from methods (Call 1)."""

    name: str = ""
    task: str = ""
    stimuli: str = ""

    @field_validator("name", "task", "stimuli", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return join_rewrite_text(value)


class PaperContextLLMResponse(BaseModel):
    """JSON shape from the paper-level rewrite LLM (no blocks)."""

    subjects: str = ""
    modalities: list[str] = Field(default_factory=lambda: ["fMRI"])
    experiments: list[PaperExperimentLLM] = Field(default_factory=list)

    @field_validator("subjects", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return join_rewrite_text(value)

    @field_validator("modalities", mode="before")
    @classmethod
    def _coerce_modalities(cls, value: Any) -> list[str]:
        if value is None or value == "":
            return ["fMRI"]
        if isinstance(value, str):
            return [value]
        return [str(item) for item in value if str(item).strip()] or ["fMRI"]


class TableRewriteBlockLLMResponse(BaseModel):
    """Per-leaf fields in the table-level rewrite JSON (Call 2)."""

    block_id: str = ""
    experimental_effect: str = ""
    effect_type: EffectType = EffectType.OTHER
    group_comparison: str = ""
    experiment_name: str = ""

    @field_validator(
        "experimental_effect",
        "group_comparison",
        "block_id",
        "experiment_name",
        mode="before",
    )
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return join_rewrite_text(value)

    @field_validator("effect_type", mode="before")
    @classmethod
    def _coerce_effect_type(cls, value: Any) -> EffectType:
        if isinstance(value, EffectType):
            return value
        raw = str(value or "").strip().lower()
        try:
            return EffectType(raw) if raw else EffectType.OTHER
        except ValueError:
            return EffectType.OTHER


class TableRewriteLLMResponse(BaseModel):
    """JSON shape from one table-level rewrite LLM call (no task)."""

    experiment_name: str = ""
    blocks: list[TableRewriteBlockLLMResponse] = Field(default_factory=list)

    @field_validator("experiment_name", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return join_rewrite_text(value)


class ExperimentBlockRecord(BaseModel):
    pmid: int
    pmcid: int
    table_id: str
    table_name: str | None = None
    block_id: str
    table_mode: TableMode
    block_labels: BlockLabels
    n_coordinates: int
    coordinates: list[list[float]]
    coordinate_space: str = "unknown"
    text: str = ""
    text_structured: dict[str, Any] = Field(default_factory=dict)
    text_sources: dict[str, Any] = Field(default_factory=dict)
    validation_status: ValidationStatus = ValidationStatus.EXACT_MATCH
    granularity: str = "effect"
    split: str = "train"
    keywords: list[str] = Field(default_factory=list)
