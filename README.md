# Exp2Brain: Investigating Experiment-Level Supervision for Text-to-Brain Activation Prediction

Exp2Brain predicts a brain activation map from a short description of one neuroimaging contrast. Supervision is at the experiment level: each training example is one contrast, paired with the activation volume built from the peaks reported for that contrast.

The encoder is SciBERT. The decoder is a 3D convolutional network. Training uses PyTorch Lightning. Maps live on a cropped 4 mm MNI grid of shape `(40, 48, 40)`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

Python 3.12 or newer. A GPU is needed for full training. Optional `.env` keys:

```bash
GEMINI_API_KEY=...    # text rewrite
HF_TOKEN=...          # upload or download runs
HF_REPO=your-user/text2brains-runs
```

Training and analysis need these files already built:

- `data/processed/experiment_blocks.jsonl`
- `data/processed/activation_maps/index.jsonl`
- `data/processed/activation_maps/**/*.npy`
- `data/processed/activation_maps/brain_mask.npy`

## Layout

| Path | Role |
|---|---|
| `src/` | Parsing, map construction, training |
| `src/benchmark/` | HCP/IBC evaluation |
| `scripts/` | Pipeline, training, analysis, and benchmark CLIs |
| `configs/` | Base training config and experiment registries |
| `data/processed/` | Exported blocks and activation maps |
| `data/external/` | Local HCP, IBC, and Neurosynth files (not committed) |
| `docs/benchmark/` | Figures embedded below |
| `outputs/text2brain/` | Checkpoints, logs, and correlation reports |
| `outputs/external_benchmark/` | Benchmark tables and brain figures |

## Data

Training maps come from published peak coordinates, not from the original statistical images.

| Source | Use |
|---|---|
| [NeuroQuery](https://neuroquery.org/) coordinate release | Peak coordinates and the paper inventory |
| [Pubget](https://pypi.org/project/pubget/) / PMC full text | Article XML, tables, captions, and methods |
| Nilearn MNI152 mask | Brain mask on the project grid |
| [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased) | Encoder weights |

Rebuild only when parsing or map construction changes. That path also needs `pubget_data/` and the NeuroQuery files.

```bash
python scripts/run_pipeline.py --step all --rewriter gemini
python scripts/build_activation_maps.py
```

`--llm-structure` and `--llm-coord-space` handle harder tables. `--keyword-split` holds out by keyword instead of by PMID. `--limit N` is for debugging.

Each reported peak is converted to MNI when needed, rendered as a 9 mm FWHM Gaussian on the 4 mm grid, brain-masked, cropped, and max-normalized.

## Train and score

Base hyperparameters are in `configs/train_text2brain.json`.

| Registry | Runs |
|---|---|
| `configs/experiments_text2brain.json` | Output activation and loss grid |
| `configs/experiments_full_text2brain.json` | Full-data runs, including the title-only control |
| `configs/experiments_overfit_text2brain.json` | Subset size, BatchNorm, and matched-step runs |

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --keep-alive

python scripts/analyze_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --splits train,val,test \
  --checkpoints best-corr,last
```

A run is stored at `outputs/text2brain/<experiment>/seed42/`, with `best-corr`, `best-mse`, and `last` checkpoints. Use **best-corr** for held-out claims. The last checkpoint is a memorization check. Train-mode correlation can disagree with eval-mode correlation when BatchNorm is on.

Title-only and shuffled-text controls:

```bash
python scripts/analyze_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --text-mode title-only \
  --splits val,test

python scripts/analyze_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse \
  --text-mode shuffled \
  --shuffle-seed 42 \
  --splits val,test
```

Those reports go under `analysis/diagnostics/` and do not replace the original-text scores. The aggregate table is `outputs/text2brain/correlation_summary.csv`. Per-sample files are `analysis/val_per_sample_correlations_best.csv` and `analysis/test_per_sample_correlations_best.csv`.

On a cloud machine, upload the code, configs, `experiment_blocks.jsonl`, and `activation_maps/`, then train there. Download a finished run with:

```bash
hf download <HF_REPO> \
  --include "full_none_mse/seed42/**" \
  --local-dir outputs/text2brain
```

## In-distribution results

Mean brain-masked Pearson *r*, seed 42, from `correlation_summary.csv`.

| Experiment | Train best | Val best | Test best |
|---|---:|---:|---:|
| `full_none_mse` | 0.090 | 0.066 | 0.064 |
| `full_relu_mse` | 0.007 | 0.006 | 0.007 |
| `sigmoid_peak_weighted_mse` | 0.089 | — | 0.064 |
| `none_peak_weighted_mse` | 0.092 | — | 0.060 |

`full_none_mse` is the strongest full-data run in that table. A ReLU output activation collapses and is not a useful baseline. Output BatchNorm can also collapse: after a large update its scale goes toward zero and the predicted map becomes nearly constant. Removing output BatchNorm makes small subsets easier to memorize, and the best validation checkpoint can get worse because that memorization starts earlier.

## External benchmark

The benchmark asks whether a model trained on peak-derived maps can recover Human Connectome Project (HCP) group z-maps from short contrast sentences. It is separate from the training Pearson score.

The reported checkpoint is `full_none_peak_weighted_mse_corr_paraphrase_v1`, seed 42, `best-corr`. Figures label it **Exp2Brain**. **Text2Brain** is the official Ngo et al. checkpoint.

### Benchmark data

`scripts/build_contrast_registry.py` writes `data/external/benchmark/hcp_ibc_contrast_registry.json`. The NIfTI files stay local.

| Source | Role |
|---|---|
| [HCP S1200](https://www.humanconnectome.org/) group task z-maps in `data/external/hcp/` | Targets. 47 contrasts. |
| [IBC](https://project.inria.fr/IBC/) maps in `data/external/ibc/` | The query is the IBC contrast sentence. For 38 contrasts, subject maps are averaged into a group map. |
| NeuroQuery | Baseline map from the same sentence. |
| Neurosynth v7 term associations, through NiMARE, in `data/external/neurosynth_cache/` | Baseline. A sentence with no vocabulary hit scores Dice AUC 0. |
| Mean of the training maps | Same prediction for every query. |
| Official Text2Brain weights | Cached under `outputs/external_benchmark/_cache/`. |

The mean IBC↔HCP Dice AUC on those 38 contrasts is 0.120. The 21 contrasts above that mean are the reliable subset. The IBC map is a reliability reference, not a model score.

Targets and predictions are resampled to `(40, 48, 40)`. Scores use voxels inside `brain_mask.npy`.

### Scores

- **Dice AUC.** From 5% to 30% of in-mask voxels, in steps of 1%, keep the voxels with the highest signed intensity and compute Dice. Integrate with the trapezoid rule. Perfect overlap is **0.25**.
- **Pearson *r*.** Correlation of the continuous masked values, before thresholding.
- **Pairwise accuracy.** For each prediction, how often it matches its own target better than the other targets. Chance is 0.50. The mean map sits at chance.

```bash
.venv/bin/python -m src.benchmark.run \
  --our-run outputs/text2brain/full_none_peak_weighted_mse_corr_paraphrase_v1/seed42
```

Add `--qualitative-only` to redraw figures from saved predictions. Outputs go to `outputs/external_benchmark/full_none_peak_weighted_mse_corr_paraphrase_v1/`.

### Benchmark results

| Model | Dice AUC, all 47 | Dice AUC, 21 reliable | Pearson *r*, all | Pearson *r*, reliable | Pairwise |
|---|---:|---:|---:|---:|---:|
| Exp2Brain | 0.107 | 0.109 | 0.294 | 0.319 | 0.605 |
| Text2Brain | 0.100 | 0.104 | 0.274 | 0.318 | 0.637 |
| NeuroQuery | 0.096 | 0.096 | 0.264 | 0.266 | 0.692 |
| Mean training map | 0.078 | 0.081 | 0.165 | 0.196 | 0.500 |
| Neurosynth | 0.061 | 0.058 | 0.103 | 0.108 | 0.681 |

Neurosynth misses `Move tongue` and `2-back vs 0-back`. Those two queries add Dice AUC 0.

Paired tests compare per-contrast Dice AUC. Positive *t* means Exp2Brain is higher.

| Baseline | *t* | *p* | *n* |
|---|---:|---:|---:|
| Text2Brain | 2.87 | 6.12×10⁻³ | 47 |
| NeuroQuery | 3.18 | 2.66×10⁻³ | 47 |
| Neurosynth | 11.61 | 2.86×10⁻¹⁵ | 47 |
| Mean training map | 9.96 | 4.63×10⁻¹³ | 47 |

Exp2Brain overlaps the correct HCP map more than the baselines. It is less able to tell contrasts apart: pairwise accuracy is lower than Text2Brain, NeuroQuery, and Neurosynth.

![Paired Dice AUC. Exp2Brain is the top row. Other rows show the paired p-value.](docs/benchmark/dice_auc_paired_tests.png)

Grey bars are the IBC↔HCP Dice AUC. Contrasts are sorted from the most reliable on the left.

![Dice AUC on the 21 reliable contrasts.](docs/benchmark/dice_auc_barplot_reliable.png)

The brain figures are three contrasts where Exp2Brain beats every baseline, drawn with seed 0: emotional face comparison vs shape comparison, move right hand, and body image 2-back vs fixation. In the overlap figure, blue is the target only, red is the prediction only, and yellow is the intersection. The left-hand percent is the top-k threshold.

![Overlap for emotional face comparison vs shape comparison.](docs/benchmark/dice_overlap_faces_shapes.png)

![Top-k surfaces for the same contrast. Each row is one threshold.](docs/benchmark/threshold_montage_faces_shapes.png)

![All three sampled contrasts at the top 20%.](docs/benchmark/contrasts_dice_20.png)

## Limitations

- Training targets are sparse Gaussians on reported peaks. They are not the original study images, and Pearson *r* is noisy when a contrast has few peaks.
- Rewritten training text still varies in quality.
- A large decoder step can drive an output BatchNorm toward zero and blank the prediction. Checkpoints are about 1 GB each.
- HCP z-maps are a different kind of target from the peak maps used in training. A Dice AUC near 0.11 is above the baselines and far from the perfect value of 0.25.
- The Dice gain does not come with a pairwise gain.
- IBC reliability exists for 38 contrasts, and 21 of those sit above the mean. That reference is not a score the model is expected to reach.
- The Neurosynth baseline is a term association, not the full website meta-analysis, and two queries have no vocabulary entry.
- One seed is reported. The brain panels are three winning contrasts, not every task.

## References

- Dockès et al., NeuroQuery
- Ngo et al., Text2Brain
- SciBERT: `allenai/scibert_scivocab_uncased`
- HCP S1200 and the Individual Brain Charting (IBC) dataset
- Nilearn, NiMARE, NeuroQuery, PyTorch Lightning, Hugging Face Hub, Pubget

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: nimare` | Run `.venv/bin/python`, not system Python |
| Analysis will not overwrite an old folder | Run `python scripts/analyze_experiments.py --migrate-analysis` once |
| Missing joined rows | Confirm an activation map exists for each exported block |
| `last-epoch` does not match the log | Training expects the final checkpoint to be the last logged epoch |
| A Hugging Face download lands in the wrong place | Download into `outputs/text2brain` |
