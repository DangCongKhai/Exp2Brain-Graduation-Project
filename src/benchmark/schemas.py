"""Schemas for the external HCP/IBC benchmark."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ContrastRegistryEntry(BaseModel):
    """One HCP contrast paired with the short query used at evaluation time."""

    contrast_id: str
    query_text: str
    hcp_path: str
    ibc_task: str | None = None
    ibc_contrast_definition: str | None = None
    paper_in_fig4: bool = False


class BenchmarkConfig(BaseModel):
    """Paths and model choices for one benchmark run."""

    registry_path: str
    our_runs: list[str] = Field(default_factory=list)
    our_checkpoint: str = "best-corr"
    baselines: list[str] = Field(default_factory=list)
    train_maps_glob: str = "data/v4_short_query/processed/activation_maps/**/*.npy"
    brain_mask_path: str = "data/v4_short_query/processed/activation_maps/brain_mask.npy"
    output_dir: str = ""
    official_checkpoint: str = "outputs/external_benchmark/_cache/ngohgia_text2brain/text2brain.safetensors"
    official_bert_dir: str = "allenai/scibert_scivocab_uncased"
    neuroquery_data_dir: str | None = None
    neurosynth_data_dir: str = "data/external/neurosynth_cache"
    repo_root: str = "."


class PerContrastScore(BaseModel):
    """Scores of one model on one contrast."""

    contrast_id: str
    query_text: str
    model: str
    dice_auc: float
    pearson_r: float | None = None
    failed: bool = False
    failure_reason: str = ""


class ReliabilityRow(BaseModel):
    """IBC versus HCP agreement for one contrast."""

    contrast_id: str
    query_text: str
    dice_auc: float
    reliable: bool
