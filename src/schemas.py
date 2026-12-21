"""Shared data models for the experiment-block pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, ConfigDict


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


class RelationKind(str, Enum):
    DIRECTIONAL_CONTRAST = "directional_contrast"
    MAIN_EFFECT = "main_effect"
    ASSOCIATION = "association"
    UNSPECIFIED = "unspecified"


class MapKind(str, Enum):
    ACTIVATION = "activation"
    CONNECTIVITY = "connectivity"


class BlockRelation(BaseModel):
    """Statistical question for one block, taken from its label and caption."""

    relation_kind: RelationKind = RelationKind.UNSPECIFIED
    left: str = ""
    right: str = ""
    operator: str = ""
    map_kind: MapKind = MapKind.ACTIVATION
    factor: str = ""
    seed: str = ""
    covariates: list[str] = Field(default_factory=list)
    source_label: str = ""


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
    text: str = ""
    task: str = ""
    stimuli: str = ""
    fallback_text: str = ""


class PaperExperimentLLM(BaseModel):
    """One paradigm extracted from methods (Call 1)."""

    task: str = ""
    stimuli: str = ""

    @field_validator("task", "stimuli", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return join_rewrite_text(value)
    
    
_GENERIC_IMAGING_ABBREVIATIONS = {"fmri", "mri", "mni", "pet", "eeg", "ba", "roi"}


def construct_abbreviations(raw: dict) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key, expansion in raw.items():
        abbreviation = str(key).strip()
        text = join_rewrite_text(expansion)
        if not abbreviation or not text:
            continue
        if abbreviation.lower() in _GENERIC_IMAGING_ABBREVIATIONS:
            continue
        out[abbreviation] = text
    return out


class PaperContextLLMResponse(BaseModel):
    """JSON shape from the paper-level rewrite LLM (no blocks)."""
    model_config = ConfigDict(extra="ignore") 
    experiments: list[PaperExperimentLLM] = Field(default_factory=list)
    abbreviations: dict[str, str] = Field(default_factory=dict)

    @field_validator("abbreviations", mode="before")
    @classmethod
    def _coerce_abbreviations(cls, value: Any) -> dict[str, str]:
        return construct_abbreviations(value)


class CoordinateSpaceLLMResponse(BaseModel):
    """JSON shape for coordinate-space extraction from caption and notes."""

    coordinate_space: str = "unknown"

    @field_validator("coordinate_space", mode="before")
    @classmethod
    def _coerce_space(cls, value: Any) -> str:
        return join_rewrite_text(value) or "unknown"


class TableRewriteBlockLLMResponse(BaseModel):
    """One block sentence from Call 2."""

    block_id: str = ""
    text: str = ""

    @field_validator("block_id", "text", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return join_rewrite_text(value)


class TableRewriteLLMResponse(BaseModel):
    """JSON shape from one table-level rewrite LLM call."""

    blocks: list[TableRewriteBlockLLMResponse] = Field(default_factory=list)


class ParaphraseCheck(str, Enum):
    """Why a paraphrase candidate was kept or set aside."""

    OK = "ok"
    PHRASE_NOT_COPIED = "phrase_not_copied"
    HIDDEN_SWAP = "hidden_swap"
    GENERIC_RENAMED = "generic_renamed"
    SIDE_NOT_FOUND = "side_not_found"
    DIRECTION_DROPPED = "direction_dropped"
    DIRECTION_FLIPPED = "direction_flipped"
    VS_GAINED_DIRECTION = "vs_gained_direction"
    COMPARE_WORD_MISSING = "compare_word_missing"
    ADDED_RELATION = "added_relation"
    ASSOCIATION_SIGN = "association_sign"
    MAIN_EFFECT = "main_effect"
    ASSOCIATION = "association"
    CONNECTIVITY = "connectivity"
    SEED = "seed"
    SYNONYM_CAP = "synonym_cap"
    TASK_REQUIRED = "task_required"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    DUPLICATE = "duplicate"
    NEAR_DUPLICATE = "near_duplicate"


class ParaphraseCandidate(BaseModel):
    """One model paraphrase, the phrases it declared, and the check it failed."""

    text: str = ""
    left_phrase: str = ""
    right_phrase: str = ""
    task_phrase: str = ""
    check: ParaphraseCheck = ParaphraseCheck.OK

    @field_validator("text", "left_phrase", "right_phrase", "task_phrase", mode="before")
    @classmethod
    def _coerce_candidate_text(cls, value: Any) -> str:
        return join_rewrite_text(value)


class ParaphraseVariant(BaseModel):
    """One paraphrase, plus the phrases it used for each relation part."""

    text: str = ""
    left_phrase: str = ""
    right_phrase: str = ""
    task_phrase: str = ""

    @field_validator("text", "left_phrase", "right_phrase", "task_phrase", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return join_rewrite_text(value)


class ParaphraseLLMResponse(BaseModel):
    """JSON shape from one block paraphrase LLM call."""

    variants: list[ParaphraseVariant] = Field(default_factory=list)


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
    text_variants: list[str] = Field(default_factory=list)
    text_variant_candidates: list[dict[str, Any]] = Field(default_factory=list)
    fallback_text: str = ""
    text_structured: dict[str, Any] = Field(default_factory=dict)
    text_sources: dict[str, Any] = Field(default_factory=dict)
    validation_status: ValidationStatus = ValidationStatus.EXACT_MATCH
    granularity: str = "effect"
    split: str = "train"
    keywords: list[str] = Field(default_factory=list)
    target_role: str = "activation_peak"


class ActivationMapIndexRecord(BaseModel):
    """One cropped activation map written from an experiment block."""

    pmid: int
    pmcid: int
    table_id: str
    block_id: str
    split: str = "train"
    coordinate_space: str = "unknown"
    assumed_mni: bool = False
    n_coordinates: int = 0
    n_peaks_in_grid: int = 0
    n_peaks_out_of_grid: int = 0
    output_shape: list[int] = Field(default_factory=lambda: [40, 48, 40])
    npy_path: str = ""
