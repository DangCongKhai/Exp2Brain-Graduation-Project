# Text2Brain Graduation Project

Contrast-level **text → brain activation map** modeling.

Given a short neuroimaging contrast description, the model predicts a cropped 4 mm MNI activation volume. The dataset is built from NeuroQuery peak coordinates and PubMed Central full text. The model is a SciBERT encoder plus a 3D convolutional decoder, trained with Lightning.

## Quick start

If `data/processed/experiment_blocks.jsonl` and `data/processed/activation_maps/` are already present:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# train one experiment
python scripts/run_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --keep-alive

# score checkpoints
python scripts/analyze_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --splits train,val,test \
  --checkpoints best-corr,last
```

## Repository layout

| Path | Role |
|---|---|
| `src/` | Pipeline, table parsing, text rewrite, activation maps, training |
| `scripts/` | CLI entry points for pipeline, training, analysis, and cloud runs |
| `configs/` | Base train config and experiment overlay registries |
| `data/mappings/` | PMID/PMCID and article-path indexes |
| `data/processed/` | Exported experiment blocks and activation maps |
| `outputs/text2brain/` | Run directories, checkpoints, logs, and analysis reports |
| `tests/` | Unit and integration tests |

## Prerequisites and data sources

### Software

- Python `>= 3.12`
- A GPU is strongly recommended for training
- Optional: Hugging Face account for uploading finished runs
- Optional: Gemini API key or a local OpenAI-compatible LLM for text rewrite

### External corpora

| Source | Used for |
|---|---|
| [NeuroQuery](https://neuroquery.org/) coordinate release | Peak coordinates and paper inventory |
| [Pubget](https://pypi.org/project/pubget/) / PMC full text | Article XML, tables, captions, methods |
| Nilearn MNI152 mask | Brain mask resampled onto the project grid |
| [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased) | Text encoder weights |

### Artifacts needed for training

These are enough to train and analyze without rebuilding the dataset:

- `data/processed/experiment_blocks.jsonl`
- `data/processed/activation_maps/index.jsonl`
- `data/processed/activation_maps/**/*.npy`
- `data/processed/activation_maps/brain_mask.npy`

Rebuild from raw text/XML only if you need to change parsing, rewriting, or map construction. That path also needs `pubget_data/`, NeuroQuery files, and the caches under `data/processed/`.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Create a `.env` in the repo root when needed:

```bash
# text rewrite
GEMINI_API_KEY=...
# or a local OpenAI-compatible endpoint for --rewriter locally

# cloud experiment upload / download
HF_TOKEN=...
HF_REPO=your-user/text2brains-runs
```

Run tests with the project interpreter:

```bash
.venv/bin/python -m pytest -q
```

## How to run

### 1. Build the dataset

Pipeline stages:

```bash
python scripts/run_pipeline.py --step inventory
python scripts/run_pipeline.py --step parse
python scripts/run_pipeline.py --step text --rewriter gemini
python scripts/run_pipeline.py --step export
python scripts/build_activation_maps.py
```

Or run the first four together:

```bash
python scripts/run_pipeline.py --step all --rewriter gemini
python scripts/build_activation_maps.py
```

Useful options:

- `--llm-structure` / `--llm-coord-space` for harder tables
- `--keyword-split` for a stricter keyword hold-out instead of a random PMID split
- `--limit N` while debugging

### 2. Train

Base hyperparameters live in `configs/train_text2brain.json`. Experiment overlays live in:

| Registry | Purpose |
|---|---|
| `configs/experiments_text2brain.json` | Output activation × loss grid |
| `configs/experiments_full_text2brain.json` | Full-data runs, including title-only control |
| `configs/experiments_overfit_text2brain.json` | Subset ladder, BatchNorm ablations, matched-step runs |

Single run:

```bash
python scripts/train_text2brain.py --config configs/train_text2brain.json
```

Named experiment grid, with analysis and optional Hugging Face upload:

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_overfit_text2brain.json \
  --only overfit_subset128_mse,overfit_subset256_mse,overfit_subset512_mse \
  --keep-alive
```

Each run is written to:

```text
outputs/text2brain/<experiment_name>/seed42/
  train_config.json
  checkpoints/
    best-corr-*.ckpt
    best-mse-*.ckpt
    last-epoch=*.ckpt
  logs/
  analysis/
```

### 3. Analyze

```bash
python scripts/analyze_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --splits train,val,test \
  --checkpoints best-corr,last
```

Text controls:

```bash
# title only
python scripts/analyze_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --text-mode title-only \
  --splits val,test

# shuffled text within the split
python scripts/analyze_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --text-mode shuffled \
  --shuffle-seed 42 \
  --splits val,test
```

What analysis writes:

- Learning curves for original-text runs
- Correlation summaries, histograms, and peak-count plots
- Per-sample CSVs for **val** and **test**, e.g. `val_per_sample_correlations_best.csv`
- Aggregate tables under `outputs/text2brain/correlation_summary.csv`

Diagnostic text modes are stored under `analysis/diagnostics/...` so they do not overwrite the original-text report.

If you have older analysis folders:

```bash
python scripts/analyze_experiments.py --migrate-analysis
python scripts/analyze_experiments.py --summary-only
```

### 4. Cloud notes

On VastAI / RunPod, sync the processed dataset and code rather than re-parsing by default:

1. Upload code, configs, `experiment_blocks.jsonl`, and `activation_maps/`
2. Install the environment
3. Train with `scripts/run_experiments.py`
4. Download runs from Hugging Face if upload was enabled

Example download:

```bash
hf download <HF_REPO> \
  --include "full_none_mse/seed42/**" \
  --local-dir outputs/text2brain
```

## Method notes

### Targets

- Reported peaks are converted to MNI when needed
- Each peak becomes a 9 mm FWHM Gaussian on a 4 mm grid
- Volumes are brain-masked, cropped to `(40, 48, 40)`, and max-normalized per map

### Model

- Encoder: SciBERT (`allenai/scibert_scivocab_uncased`)
- Projection into a low-resolution 3D tensor
- Decoder: transposed 3D convolutions to the cropped map
- Optional output BatchNorm and output activations (`none`, `sigmoid`, `relu`)

### Training and evaluation

- Losses include MSE, brain-masked MSE, peak-weighted MSE, and combinations
- Main metric is brain-masked Pearson correlation
- Prefer the **best validation correlation** checkpoint for generalization claims
- The final checkpoint is useful for memorization checks; it is not always the best held-out model
- Train-mode logged correlation can disagree with eval-mode scoring because of BatchNorm

### Important experimental findings so far

- More training examples improve best validation correlation on the 128 → 256 → 512 ladder, but gains are modest
- Removing output BatchNorm makes memorization easier, but the best validation checkpoint can get worse because memorization starts earlier
- Output BatchNorm can collapse after a large update: gamma shrinks toward zero and predictions become nearly constant
- Matched-update comparisons (`max_steps` + shared validation grid) are the right way to compare 512-example vs full-data learning

## Current results

Numbers below are mean Pearson *r* from `outputs/text2brain/correlation_summary.csv` for seed 42. Prefer the **best** checkpoint columns for generalization.

### Full-data and baseline grid

| Experiment | Train best | Val best | Test best |
|---|---:|---:|---:|
| `full_none_mse` | 0.090 | 0.066 | 0.064 |
| `full_relu_mse` | 0.007 | 0.006 | 0.007 |
| `sigmoid_peak_weighted_mse` | 0.089 | — | 0.064 |
| `none_peak_weighted_mse` | 0.092 | — | 0.060 |

`full_none_mse` is currently the strongest full-data original-text run in the summary table. ReLU output activation collapses and should not be treated as a competitive baseline.

### Subset ladder

| Experiment | Train best | Val best | Test best | Notes |
|---|---:|---:|---:|---|
| `overfit_subset128_mse` | 0.073 | 0.034 | 0.035 | Slow fit; last ≈ best |
| `overfit_subset256_mse` | 0.060 | 0.039 | 0.040 | Final checkpoint collapsed |
| `overfit_subset512_mse` | 0.071 | 0.044 | 0.043 | Last checkpoint memorizes train (~0.97) |
| `...128_no_output_bn` | 0.128 | 0.025 | 0.024 | Easy train fit; weaker held-out best |
| `...512_no_output_bn` | 0.121 | 0.032 | 0.031 | Same pattern at 512 |

Interpretation in one sentence: the model can memorize small subsets, especially without output BatchNorm, but held-out correlation stays low and selected generalization checkpoints remain around 0.03–0.07.

Per-sample files for inspection:

```text
outputs/text2brain/<experiment>/seed42/analysis/val_per_sample_correlations_best.csv
outputs/text2brain/<experiment>/seed42/analysis/test_per_sample_correlations_best.csv
```

## Limitations

- Targets are sparse coordinate-derived maps, not full statistical images from the original studies
- Rewritten text quality varies; residual caption chrome or weak task wording still appears
- Pearson correlation on sparse maps is noisy for few-peak contrasts
- Large decoder learning rates without clipping can produce irreversible blank-map collapses
- Checkpoints are large (~1 GB each); keep uploads and local sync deliberate

## Next steps

1. **Text paraphrase augmentation**  
   Generate multiple paraphrases per contrast sentence and sample among original + paraphrases during training. Keep val/test on the original wording.

2. **Matched-update full vs 512 comparison**  
   Finish and interpret `overfit_subset512_mse_matched_steps` against `overfit_full_mse_matched_steps` with `scripts/compare_matched_updates.py`.

3. **Stabilization without relying on output BatchNorm**  
   Keep output BatchNorm off or carefully controlled; lower decoder LR and/or add gradient clipping so memorization does not outrun generalization.

4. **External benchmark**  
   Evaluate on HCP group z-maps using contrast sentences written in the same style as the training text, after resampling onto the project grid.

5. **Text-quality audit**  
   Continue peak-count stratified inspection of training sentences and reject or rewrite weak examples before the next large train.

## Resources

- Dockès et al., NeuroQuery: comprehensive atlas of the human brain map
- SciBERT: `allenai/scibert_scivocab_uncased`
- Nilearn / NiMARE for MNI handling and coordinate utilities
- PyTorch Lightning for training
- Hugging Face Hub for run storage
- Pubget for PMC article download

## Troubleshooting

| Symptom | Likely fix |
|---|---|
| `ModuleNotFoundError: nimare` | Use `.venv/bin/python`, not system Python |
| Analysis refuses to overwrite old folders | Run `--migrate-analysis` once |
| Missing joined rows | Confirm activation map files exist for the exported blocks |
| `last-epoch` epoch mismatch | Training now fails if the final checkpoint is not the last logged epoch; rerun or restore the correct file |
| HF download path looks wrong | Download into `outputs/text2brain` so paths stay `<experiment>/seed42/...` |
