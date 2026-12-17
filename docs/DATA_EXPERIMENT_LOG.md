# Data and experiment log

Dataset versions, the experiment names trained on them, and the git commits that mark each version. The experiment-name suffix is the short handle (`rewrite_v2`). This file is the explanation. Run directories are `outputs/text2brain/<experiment_name>/seed<N>`, so a new suffix does not overwrite an older run.

## rewrite_v1

Text and fidelity rules from the export used by the first full-data runs. That export is not the current `data/processed/experiment_blocks.jsonl`.

**What changed**

- Earlier LLM rewrite and stricter fidelity checks than rewrite_v2
- Training still read `fallback_text` when it was non-empty, then `text`

**Milestone commit:** not pinned

The pre-v2 export was not recorded against a git SHA. Do not treat a later text-construction commit as the data that those runs saw.

**Samples used** (scored examples in `outputs/text2brain/full_none_mse/seed42/analysis/`; the same counts are on `full_relu_mse` and `full_title_only_mse`)

- Train: 8766
- Val: 1551
- Test: 1146
- Total: 11463

These are blocks that had text and a matching activation map. `full_none_peak_weighted_mse` has no local analysis, so its count is not recorded here.

**Experiments on this data**

- `full_none_mse` — local run at `outputs/text2brain/full_none_mse/seed42`
- `full_none_peak_weighted_mse` — same registry generation; no local run directory in this checkout
- Other full-data names already under `outputs/text2brain/` (`full_relu_mse`, `full_title_only_mse`) used this generation as well

## rewrite_v2

Local export used by the rewrite_v2 runs. `experiment_blocks.jsonl` and `blocks_with_text.jsonl` have since been replaced by rewrite_v3. Full local LLM rewrite, task-frame variety, soft include cues, and fidelity that only rejects an empty sentence. Recheck left `fallback_text` empty, so training uses the rewritten `text`.

**What changed**

- Full local rewrite (`qwen/qwen3.5-9b`) with per-block `task_frame` variety
- Soft `must_include` cues; `must_not_include` left empty
- Fidelity no longer enforces keywords or abbreviations
- Recheck cleared every non-empty `fallback_text`
- Activation maps were not rebuilt

**Code context:** `c3445cc` — `fix(text-construction): loosen fidelity check`

**Snapshot** (from `data/processed/dataset_summary.json` on this working tree)

- Blocks: 10775 (3660 PMIDs)
- Splits: train 8240, val 1457, test 1078
- Rewrite model: `qwen/qwen3.5-9b`
- Paper rewrite calls: 4139; table rewrite calls: 7044; rewrite cache hits: 0

The processed JSONL and parquet are local files. This milestone does not commit those dumps.

**Milestone commit:** `3114389` — `docs: record rewrite_v2 data milestone and full-train experiment names`

**Experiments on this data**

- `full_none_mse_rewrite_v2`
- `full_none_peak_weighted_mse_rewrite_v2`
- `full_none_peak_weighted_mse_corr_rewrite_v2` — same export, peak-weighted MSE plus a correlation term (`corr_weight` 0.01), original sentences only

**How to run**

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_mse_rewrite_v2,full_none_peak_weighted_mse_rewrite_v2
```

## paraphrase_v1

Variants of the rewrite_v2 sentences. rewrite_v3 replaced `blocks_with_text.jsonl` and `experiment_blocks.jsonl`, so this generation survives in the runs below, not in the current export. Training samples one variant per train item. Val and test stay on the original `text`.

**What changed**

- `--step paraphrase` reads `data/processed/blocks_with_text.jsonl`, caches calls in `data/processed/paraphrase_cache/{pmid}.json`, and writes `text_variants` back into that file
- `--step export` copies `text_variants` into `experiment_blocks.jsonl`
- Each variant list starts with the original sentence and keeps up to four paraphrases that are not duplicates

**How to build**

```bash
python scripts/run_pipeline.py --step paraphrase
python scripts/run_pipeline.py --step export --skip-api
```

A spot-check uses `--limit` and leaves the remaining rows unchanged. Reruns skip blocks whose source text and prompt fingerprint still match the cache.

**Experiments on this data**

- `full_none_peak_weighted_mse_corr_paraphrase_v1` — same hybrid loss as `full_none_peak_weighted_mse_corr_rewrite_v2`, with `use_text_variants` on

**How to run**

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_peak_weighted_mse_corr_rewrite_v2

python scripts/run_experiments.py \
  --experiments configs/experiments_full_text2brain.json \
  --only full_none_peak_weighted_mse_corr_paraphrase_v1
```

## rewrite_v3

Current local export. The parser was rerun, every paper was rewritten from scratch, and paraphrases were added before export. The files overwrite the rewrite_v2 paths. Activation maps were not rebuilt.

**What changed**

- A header row can hold more than one x/y/z peak. A mean column stays a peak when the same header also spans a standard-deviation column
- A short x/y/z header row lines up under its coordinate parent. Statistic headers are not treated as contrast labels, and a degrees-of-freedom note does not split a section banner
- `Max Z (mm)` counts as the z coordinate. `Max Z` without a unit stays a statistic
- Table matching uses the table id first. The printed label is only a fallback, because labels such as `(a)` repeat inside one article
- The trusted-table list grew from 12 to 66 reviewed tables. Each of those tables is forced to `exact_match`
- The structure LLM made no calls on this export
- Full local rewrite (`qwen/qwen3.5-9b`) with 30 workers and `--force-rewrite` (rewrite cache hits: 0)
- Paraphrases were generated for the new sentences. Each `text_variants` list still starts with the original sentence
- Non-peak filter: result wording keeps a table as peaks even when the caption also names a seed, an ROI, or an atlas. Examples are local maxima, clusters showing an effect, a significant association or change, activation coordinates, and z-values. Captions that only locate seeds or ROIs stay out. Export recomputes the role instead of trusting the stored one. This rescued 27 blocks from 22 tables

**Code context:** `75d123c` — `fix(table-parsing): extract many coordinates inside one cell`, plus the uncommitted parser edits on that commit. A checkout of `75d123c` alone does not reproduce this export.

**Snapshot** (from `data/processed/dataset_summary.json` on this working tree)

- Parsed blocks: 10840. Export holds out 64 non-peak blocks (63 ROI catalogs, 1 optode table), leaving 10776 blocks (3671 PMIDs)
- Splits: train 8241, val 1455, test 1080
- Random PMID split. Keyword hold-out was off
- Tables: 6939. Coordinate-set agreement with NeuroQuery: 6882 `exact_match` (0.9918). Remaining: mismatch 36, subset 14, superset 6, no coordinates parsed 1
- Rewrite model: `qwen/qwen3.5-9b`. Paper rewrite calls: 4141; table rewrite calls: 6964
- Paraphrase model: `qwen/qwen3.5-9b`. Generated: 8243 blocks; cache hits: 2597. Variant-count histogram on the 10840 parsed blocks: 5 variants 3656, 4 variants 4108, 3 variants 2045, 2 variants 817, original only 214
- Of the 10776 exported blocks, 10567 have more than one text variant
- Activation-map index is still the 11 Dec 2026 file (10773 rows). 357 exported blocks have no map (train 273, val 42, test 42), and 354 indexed maps have no block in this export. A block whose coordinates changed and whose id stayed the same still points at the old volume until `scripts/build_activation_maps.py` is run

The processed JSONL and parquet are local files. This milestone does not commit those dumps.

**Milestone commit:** not pinned

**Agreement with NeuroQuery**

The 0.9918 rate is coordinate-set agreement with the NeuroQuery TSV after the trusted-table override. Those 66 tables were reviewed because they disagreed, then forced to `exact_match`. This is not a score against a human-annotated gold set. Reported model scores on this export are conditional on these automatic targets.

**Experiments on this data**

Stage 1 only. The encoder stays frozen and the decoder trains. Every run samples paraphrases; val and test stay on the original `text`. `shuffle_train_text` is off. Names live in `configs/experiments_v3_text2brain.json`.

- `v3_frozen_encoder_brain_masked_mse_paraphrase`
- `v3_frozen_encoder_brain_masked_peak_weighted_mse_paraphrase` — `peak_weight` 10
- `v3_frozen_encoder_brain_masked_peak_weighted_mse_corr_paraphrase` — `peak_weight` 10, `corr_weight` 0.01

Encoder-unfreeze runs and the training-time swapped-text control are added to that file after a winning loss exists. They are not in the registry yet.

**How to build**

```bash
python scripts/run_pipeline.py --step parse --skip-api
python scripts/run_pipeline.py --step text --rewriter locally --rewrite-workers 30 --force-rewrite
python scripts/run_pipeline.py --step paraphrase --paraphrase-provider locally
python scripts/run_pipeline.py --step export --skip-api
python scripts/build_activation_maps.py
```

The map command is the remaining step. Parse through export have already been run for this snapshot. A change to the non-peak filter needs only the export and map steps, because the text and paraphrases for every parsed block already exist in `blocks_with_text.jsonl`.

**How to run**

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_v3_text2brain.json \
  --only v3_frozen_encoder_brain_masked_mse_paraphrase,v3_frozen_encoder_brain_masked_peak_weighted_mse_paraphrase,v3_frozen_encoder_brain_masked_peak_weighted_mse_corr_paraphrase
```
