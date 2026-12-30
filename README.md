# Exp2Brain: Investigating Experiment-Level Supervision for Text-to-Brain Activation Prediction

Exp2Brain predicts a brain activation map from a short description of one neuroimaging contrast. Supervision is at the experiment level: each training example is one contrast, paired with the activation volume built from the peaks reported for that contrast.

The encoder is SciBERT. The decoder is a 3D convolutional network. Training uses PyTorch Lightning. Maps live on a cropped 4 mm MNI grid of shape `(40, 48, 40)`.

![Exp2Brain pipeline. The parser turns each table contrast into a target map. An LLM rewrites and paraphrases the contrast text. Fine-tuned SciBERT and a 3D transposed-convolution decoder predict the map from one sampled sentence.](docs/exp2brain_architecture.png)

*Figure 1. Exp2Brain pipeline. The parser reads each activation table and builds one target map per contrast from its reported peaks. Qwen3.5 uses the paper title, abstract, methods, table labels, captions, and notes to rewrite each contrast as a short sentence and generate paraphrases. During training, one sentence is sampled per map. Fine-tuned SciBERT encodes it into a 768-d vector. A dense layer reshapes that vector into a 4 × 5 × 4 volume with 64 channels. Three transposed-convolution blocks upsample it, and a final 3 × 3 × 3 convolution produces the one-channel activation map.*

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

Python 3.12 or newer. A GPU is needed for full training. Optional `.env` keys:

```bash
LOCAL_BASE_URL=http://localhost:1234/v1   # OpenAI-compatible endpoint for text rewrite and paraphrase
LOCAL_MODEL=qwen/qwen3.5-9b               # model used to build v6_more_papers
HF_TOKEN=...                              # upload or download runs
HF_REPO=your-user/text2brains-runs
```

The default rewriter is `locally`, which calls the endpoint above. `GEMINI_API_KEY` is only needed with `--rewriter gemini`.

Training and analysis on the reported v6 runs need these files already built:

- `data/v6_more_papers/processed/experiment_blocks.jsonl`
- `data/v6_more_papers/processed/activation_maps/index.jsonl`
- `data/v6_more_papers/processed/activation_maps/**/*.npy`
- `data/v6_more_papers/processed/activation_maps/brain_mask.npy`

An experiment picks its folder through the `dataset` field in its registry entry. The v6 runs set `"dataset": "v6_more_papers"`.

## Layout

| Path | Role |
|---|---|
| `src/` | Parsing, map construction, training |
| `src/benchmark/` | HCP/IBC evaluation |
| `scripts/` | Pipeline, training, analysis, and benchmark CLIs |
| `configs/` | Base training config and experiment registries |
| `data/<dataset>/processed/` | Exported blocks, caches, and activation maps for one dataset version |
| `data/external/` | Local HCP, IBC, and Neurosynth files (not committed) |
| `docs/` | Pipeline, map-construction, model, and benchmark figures |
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
python scripts/run_pipeline.py --dataset v6_more_papers --step all --rewriter locally --paraphrase-provider locally
python scripts/build_activation_maps.py --dataset v6_more_papers
```

`--llm-structure` and `--llm-coord-space` handle harder tables. `--keyword-split` holds out by keyword instead of by PMID. `--limit N` is for debugging.

Each reported peak is converted to MNI when needed, rendered as a 9 mm FWHM Gaussian on the 4 mm grid, brain-masked, cropped, and max-normalized.

![Activation-map construction from paper XML. Tables are parsed into contrast peaks. Peak coordinates and coordinate space are resolved on two branches, then joined at rasterization.](docs/brain_activation_map_curation_flow.png)

*Figure 2. Construction of experiment-level activation maps. The parser extracts peaks for each contrast. Non-peak tables are removed, and failed tables fall back to NeuroQuery coordinates. Coordinate space is resolved from the paper, with an LLM fallback, then Talairach peaks are converted to MNI. Peaks are rasterized as 9 mm FWHM Gaussians on the 4 mm grid and prepared as the training target.*

The current v6 export is the seed-42 paper split. Extra paper splits reuse the same maps and rewrite only the `split` labels:

```bash
python scripts/build_split_seeds.py --dataset v6_more_papers --split-seeds 43,44,45,46
```

That writes `data/v6_more_papers/processed/splits/split_seed_<N>/experiment_blocks.jsonl`. Training for `v6_relaxed_more_papers_split<N>` reads that file. The shared maps stay in `activation_maps/`. The canonical `experiment_blocks.jsonl` is left unchanged.

## Model

![Exp2Brain model. A contrast sentence is encoded by fine-tuned SciBERT, projected to a 3D feature volume, and decoded into a predicted activation map.](docs/model_architecture.png)

*Figure 3. Exp2Brain model. Fine-tuned SciBERT encodes the contrast sentence into a 768-d vector. A dense layer reshapes that vector into a 4 × 5 × 4 volume with 64 channels. Three transposed-convolution blocks upsample it, and a final 3 × 3 × 3 convolution produces the one-channel predicted activation map.*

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

Paper-split cross-validation keeps training seed 42 and changes only the held-out papers. `seed42` in the run folder is the training seed. The split seed is in the experiment name:

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_v6_text2brain.json \
  --only v6_relaxed_more_papers_split43,v6_relaxed_more_papers_split44,v6_relaxed_more_papers_split45,v6_relaxed_more_papers_split46 \
  --seeds 42 \
  --keep-alive
```

Each finished run is `outputs/text2brain/v6_relaxed_more_papers_split<N>/seed42/`. After the HCP/IBC benchmark for those runs and for the original `v6_relaxed_more_papers/seed42` run:

```bash
python scripts/aggregate_cv_splits.py
```

That report compares the five paper splits. It is separate from the five training-seed summary.

On a cloud machine, upload the code, configs, `experiment_blocks.jsonl`, and `activation_maps/`, then train there. Finished runs are uploaded to `HF_REPO`. Download one the same way as in [Model weights](#model-weights), changing the `--include` path to the run you want.

## Model weights

Checkpoints and analysis reports for every run in this README are on Hugging Face: [DangCongKhai/text2brains-runs](https://huggingface.co/DangCongKhai/text2brains-runs). Each run sits in `<experiment>/seed<N>/`. The reported model is `v6_relaxed_more_papers`, seeds 42–46. The control runs `v6_relaxed_more_papers_no_text_variants` and `v6_relaxed_more_papers_shuffle_train_text` are there too.

```bash
hf download DangCongKhai/text2brains-runs \
  --include "v6_relaxed_more_papers/seed42/**" \
  --local-dir outputs/text2brain
```

This places the run at `outputs/text2brain/v6_relaxed_more_papers/seed42/`, where the analysis and benchmark commands below expect it. No token is needed. Each seed holds three checkpoints of about 1.4 GB each. To fetch only the one used for held-out scores, add `--exclude "*best-mse*" --exclude "*last-epoch*"`.

## In-distribution results

Mean brain-masked Pearson *r* on the `v6_more_papers` splits, from each run's `analysis/correlation_summary.csv`. Val and test use the `best-corr` checkpoint. Last-epoch train *r* measures memorization. Five-seed rows show mean ± SD over seeds 42–46. Control rows are seed 42.

| Run | Val *r* | Test *r* | Train *r*, last epoch |
|---|---:|---:|---:|
| `v6_relaxed_more_papers`, 5 seeds | 0.0794 ± 0.0002 | 0.0756 ± 0.0006 | 0.275 ± 0.004 |
| `v6_relaxed_more_papers`, seed 42 | 0.0794 | 0.0759 | 0.268 |
| No paraphrases (`v6_relaxed_more_papers_no_text_variants`) | 0.0774 | 0.0729 | 0.350 |
| Shuffled training pairs (`v6_relaxed_more_papers_shuffle_train_text`) | 0.0568 | 0.0549 | 0.204 |
| Shuffled text at inference, seed 42 checkpoint | 0.0405 | 0.0387 | — |

Training on mismatched text–map pairs cuts held-out *r* by about 30%, and feeding wrong sentences to the trained model halves it. The paired text carries signal beyond a spatial prior. The shuffled-pair model still scores above 0 because an average activation pattern correlates with most maps. That model is no better than the mean training map on HCP (see below).

Removing paraphrases lowers held-out *r* and raises last-epoch train *r* from 0.268 to 0.350, so paraphrases reduce memorization. On HCP that run has a higher Dice AUC (0.109) but lower pairwise accuracy (0.556) and higher between-query correlation (0.845) than the seed 42 v6 run. It moves toward one shared map.

The v5 five-seed run (`v5_relaxed_short_query_tags`) reaches val 0.0764 ± 0.0006 and test 0.0759 ± 0.0003. Its splits come from a smaller paper set, so compare v5 and v6 on the HCP benchmark rather than on these numbers.

## External benchmark

The benchmark asks whether a model trained on peak-derived maps can recover Human Connectome Project (HCP) group z-maps from short contrast sentences. It is separate from the training Pearson score.

The reported run is `v6_relaxed_more_papers` on `v6_more_papers`, five seeds, `best-corr`. Figures label it **Exp2Brain**. **Text2Brain** is the official Ngo et al. checkpoint.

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
  --our-run outputs/text2brain/v6_relaxed_more_papers/seed42

.venv/bin/python scripts/aggregate_benchmark_seeds.py \
  --experiment v6_relaxed_more_papers
```

The aggregate writes `outputs/external_benchmark/v6_relaxed_more_papers/seed_summary.json`.
Draw the publication figures from the archived per-contrast scores and seed summary:

```bash
.venv/bin/python -m scripts.plot_benchmark_seed_aggregate \
  --benchmark-dir outputs/external_benchmark/v6_relaxed_more_papers \
  --label "Exp2Brain v6"
```

### Benchmark results

Five-seed means for `v6_relaxed_more_papers`, seeds 42–46. Exp2Brain values include the seed standard deviation. Baseline scores do not change with the training seed.

| Model | Dice AUC, all 47 | Dice AUC, 21 reliable | Pearson *r*, all | Pearson *r*, reliable | Pairwise | Between-query |
|---|---:|---:|---:|---:|---:|---:|
| Exp2Brain | 0.104 ± 0.002 | 0.109 ± 0.002 | 0.286 ± 0.006 | 0.326 ± 0.010 | 0.651 ± 0.027 | 0.608 ± 0.047 |
| Text2Brain | 0.100 | 0.104 | 0.274 | 0.318 | 0.637 | 0.625 |
| NeuroQuery | 0.096 | 0.096 | 0.264 | 0.266 | 0.692 | 0.259 |
| Mean training map | 0.077 | 0.081 | 0.162 | 0.193 | 0.500 | 1.000 |
| Neurosynth | 0.061 | 0.058 | 0.103 | 0.108 | 0.681 | 0.119 |

The mean-map baseline averages the saved Gaussian volumes in each run’s training split. It uses the same map for all queries. The corrected baseline averages 8,239 v5 maps or 13,036 v6 maps for the canonical splits.

Neurosynth misses `Move tongue` and `2-back vs 0-back`. Those two queries add Dice AUC 0.

The five-seed paired tests average each contrast across seeds, then compare Exp2Brain with each baseline. Positive *t* means Exp2Brain is higher. The boxplot displays the unadjusted paired-sample *t*-test *p*-values. The archived Holm-adjusted Wilcoxon results are listed separately for the prespecified benchmark criterion.

| Baseline | Dice *t* | Paired *t*-test *p* | Holm Wilcoxon *p* | *n* |
| ---: | ---: | ---: | ---: | ---: |
| Text2Brain | 2.56 | 0.01394 | 0.01877 | 47 |
| NeuroQuery | 2.44 | 0.01845 | 0.01920 | 47 |
| Neurosynth | 12.60 | 3.42×10⁻¹⁶ | 5.68×10⁻¹² | 45 |
| Mean training map | 9.29 | 3.98×10⁻¹² | 2.81×10⁻¹⁰ | 47 |

The paired Dice difference versus Text2Brain is +0.0046, with a 95% interval of [0.0010, 0.0082]. Versus the v5 five-seed result the Dice difference is +0.0025, with a 95% interval of [-0.0007, 0.0056].

Three claims were fixed before the five-seed runs:

- Dice beats Text2Brain: met. Mean Dice is higher, all five seeds win, and the Holm Wilcoxon *p* is below 0.05.
- Pairwise closes the gap with Text2Brain: met. The bootstrap difference is +0.018, with a 95% interval of [-0.033, 0.060]. The interval includes 0 and stays above -0.05.
- Between-query correlation stays below 0.70: met. The five-seed mean is 0.608.

Exp2Brain has the highest mean Dice among these models. NeuroQuery still ranks maps more distinctly: its pairwise accuracy is 0.692 and its between-query correlation is 0.259.

Each boxplot point represents one HCP contrast. Exp2Brain scores are averaged over training seeds 42–46 within each contrast. The annotations give unadjusted, two-sided paired-sample *t*-test *p*-values against Exp2Brain. Neurosynth has 45 paired contrasts because two queries failed. The other comparisons have 47.

![HCP Dice AUC across contrasts using seeds 42–46, with paired-sample t-test p-values.](docs/benchmark/dice_auc_paired_t_test_five_seeds.png)

The reliable-subset plot shows Exp2Brain's five-seed mean and ±1 sample standard deviation for each contrast. The baseline scores and the grey IBC–HCP reference bars are fixed. The 21 contrasts are sorted by IBC–HCP Dice AUC. Crosses mark the two Neurosynth queries with no prediction.

![Dice AUC on the 21 reliable contrasts, with Exp2Brain error bars across five training seeds.](docs/benchmark/dice_auc_barplot_reliable_five_seeds.png)

The seed-42 brain figures show **Visual feature matching vs fixation**, **Move right hand**, **Mental motion vs random motion**. Exp2Brain has higher Dice AUC than all four baselines on these examples. The selection ranks Dice AUC winners with IBC maps first and picks at most one contrast per HCP task family with no shared label keywords.

Each continuous map has a horizontal color scale directly below the brains, in native intensity units. The scale endpoints show the displayed cutoff and maximum. The multi-contrast figure pairs each comparison map with its top-k overlap against HCP. In both overlap figures, blue marks target-only voxels, yellow marks the intersection, and red marks prediction-only voxels. Dice uses the complete top-k voxel masks. Exp2Brain's Dice is bold when it exceeds the other displayed predictions at that threshold. IBC is a reference map.

![Top-k mask overlap for Visual feature matching vs fixation.](docs/benchmark/dice_overlap_relational_match.png)

![Top 10%, 20%, and 30% surface maps with individual intensity scales for Visual feature matching vs fixation.](docs/benchmark/threshold_montage_relational_match.png)

![Three contrasts at the top 20%, with intensity scales and color-coded overlap against HCP.](docs/benchmark/contrasts_dice_20.png)

### Long HCP descriptions

This exploratory comparison uses 27 HCP contrasts with long prompts, including 11 of the original reliable contrasts. Each Exp2Brain contrast score is averaged over seeds 42–46. The two-sided paired-sample *t*-test uses one pair per contrast, as in the short-description benchmark.

| Baseline | Dice AUC difference | Paired *t* | Paired *t*-test *p* | Holm Wilcoxon *p* |
| ---: | ---: | ---: | ---: | ---: |
| Text2Brain | +0.00401 | 3.01 | 0.00570 | 0.01400 |
| NeuroQuery | +0.01481 | 2.95 | 0.00662 | 0.01400 |
| Neurosynth | +0.04026 | 6.82 | 3.07×10⁻⁷ | 4.17×10⁻⁶ |
| Mean training map | +0.02971 | 5.65 | 6.04×10⁻⁶ | 9.07×10⁻⁵ |

The long-prompt Dice AUC difference versus Text2Brain has a 95% paired interval of [+0.00127, +0.00674]. The separate comparison of Exp2Brain with its own short-prompt results on the same targets gives +0.00404, with a 95% interval of [−0.00292, +0.01101] and a paired *p* of 0.244. [Protocol and result locations](docs/benchmark/prompt_registries.md#long-hcp-descriptions)

![Long-description Dice AUC with five-seed averages and paired-sample t-test p-values.](docs/benchmark/dice_auc_paired_t_test_hcp_long_five_seeds.png)

![Dice AUC with the exact inputs for the 11 reliable long-description contrasts and five-seed Exp2Brain error bars.](docs/benchmark/dice_auc_barplot_reliable_hcp_long_five_seeds.png)

## Limitations

- Training targets are sparse Gaussians on reported peaks. They are not the original study images, and Pearson *r* is noisy when a contrast has few peaks.
- Rewritten training text still varies in quality.
- Pairwise accuracy is statistically tied with Text2Brain and still below NeuroQuery. Future investigation in adding more papers can help!
- Between-query correlation is about 0.61, so predicted maps remain fairly similar across queries.
- IBC reliability exists for 38 contrasts, and 21 of those sit above the mean. That reference is not a score the model is expected to reach.
- The Neurosynth baseline is a term association, not the full website meta-analysis, and two queries have no vocabulary entry.
- Five seeds are reported. The brain panels are examples, not every task.

## License

Copyright (c) 2026 Dang Cong Khai. All rights reserved. You may not copy, modify, distribute, or use this code without written permission. VNUK faculty, staff, and students may use it, with credit, for non-commercial teaching, research, assessment, and archiving. See [LICENSE](LICENSE).

Third-party models, datasets, and article content keep their own terms. These include SciBERT, NeuroQuery, Neurosynth, HCP, IBC, and PubMed Central.

## References

- Dockès et al., NeuroQuery
- Ngo et al., Text2Brain
- SciBERT: `allenai/scibert_scivocab_uncased`
- HCP S1200 and the Individual Brain Charting (IBC) dataset
- Nilearn, NiMARE, NeuroQuery, PyTorch Lightning, Hugging Face Hub, Pubget

## Troubleshooting

| Symptom                                          | Fix                                                                                                            |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: nimare`                    | Run `.venv/bin/python`, not system Python or activate your virtual environment by: `source .venv/bin/activate` |
| Analysis will not overwrite an old folder        | Run `python scripts/analyze_experiments.py --migrate-analysis` once                                            |
| Missing joined rows                              | Confirm an activation map exists for each exported block                                                       |
| `last-epoch` does not match the log              | Training expects the final checkpoint to be the last logged epoch                                              |
| A Hugging Face download lands in the wrong place | Download into `outputs/text2brain`                                                                             |

For more information, please contact Dang Cong Khai at dangcongkhai2k5@gmail.com!
