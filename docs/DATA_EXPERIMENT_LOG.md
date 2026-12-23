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

## v5_short_query_tags

Current training dataset, recorded before the PMC full-text copy and download. The files live under `data/v5_short_query_tags/`. This snapshot is the old corpus. Later recovered papers are added in a new dataset folder, and these counts stay as the comparison point.

**What changed**

- Dataset files are versioned under `data/v5_short_query_tags/{processed,quarantine}`
- Short contrast sentences, with paraphrase candidates kept and tagged by the first failed check
- Relaxed training samples the original sentence plus candidates tagged `ok`, `hidden_swap`, `phrase_not_copied`, `side_not_found`, `direction_dropped`, `compare_word_missing`, `synonym_cap`, or `task_required`
- Strict training samples only candidates tagged `ok`
- Local articles still come from the Pubget tree. `pmcids.txt` lists 7692 PMCIDs, and 3708 of those articles are already indexed

**Code context:** working tree `1ed0de9e1a9d2a138ebc0904a7fb044efec9b732` on `fix/dataset_v3_evaluation`. The dataset manifest records `4b96269754e0558a0fd65a32e166b4462c7b6f3c`.

**Snapshot** (from `data/v5_short_query_tags/processed/dataset_summary.json` and the local work queue)

- Parsed blocks: 10840. Export holds 10776 blocks (3671 PMIDs)
- Splits: train 8241, val 1455, test 1080
- Random PMID split. Keyword hold-out was off
- Tables: 6939. Coordinate-set agreement with NeuroQuery: 6882 `exact_match` (0.9918). Remaining: mismatch 36, subset 14, superset 6, no coordinates parsed 1
- Rewrite model: `qwen/qwen3.5-9b`. Papers with text: 3708
- Paraphrase cache hits: 10840. Generated on this export: 0. Check counts include `ok` 22310 and `phrase_not_copied` 30386
- Of the 10776 exported blocks, 6440 have more than the original sentence and 4336 have the original only
- Activation-map index: 10774 rows. One train block has no map
- Work queue: 27592 rows. Ready: 6939 rows from 3708 PMIDs. `no_fulltext`: 20653 rows from 9751 PMIDs
- Corpus coverage: 7692 requested PMCIDs, 3708 indexed articles, 3984 missing. Some of the 9751 `no_fulltext` PMIDs were never in `pmcids.txt`

The processed JSONL and parquet are local files. This milestone does not commit those dumps.

**Milestone commit:** not pinned

**Experiments on this data**

Names live in `configs/experiments_v5_text2brain.json`. Both runs use the unfrozen encoder, `brain_masked_peak_weighted_mse_corr`, `peak_weight` 10, and `corr_weight` 0.01.

- `v5_strict_short_query_tags` — `text_variant_checks` is `ok` only
- `v5_relaxed_short_query_tags` — relaxed check list above. Five-seed HCP/IBC scores are under `outputs/external_benchmark/v5_relaxed_short_query_tags/`

**How to build**

```bash
python scripts/run_pipeline.py --dataset v5_short_query_tags --step export --skip-api
```

The export already exists. Rebuilding maps uses `scripts/build_activation_maps.py` against this dataset folder.

**How to run**

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_v5_text2brain.json \
  --only v5_relaxed_short_query_tags
```

**PMC fetch after the v5 snapshot**

The v5 snapshot above is unchanged. These counts are the Pubget copy and the missing-paper download.

- Copied Pubget papers: 3708
- Copy failures: 0
- Requested missing PMCIDs: 3984
- Request failures: 0
- OAI errors: 1832
- Full-text articles saved: 2152
- Papers with no PMID: 0
- Tables with cells: 18126
- Matching coordinate tables: 9999
- Verified contrast blocks: 15877
- New downloaded tables with matching coordinates: 3202
- New downloaded verified contrast blocks: 5234
- Copied papers whose table ids changed: 0

## v6_more_papers

The dataset that adds recovered PMC full text to the v5 snapshot. Files live under `data/v6_more_papers/`. The v5 counts above stay the comparison point.

**Snapshot** (from `data/v6_more_papers/processed/dataset_summary.json`)

- Export holds 17064 blocks (5789 PMIDs)
- Splits: train 13039, val 2316, test 1709
- Tables: 10951. Coordinate-set agreement with NeuroQuery: 10706 `exact_match` (0.9776)

**Experiment**

`v6_relaxed_more_papers` in `configs/experiments_v6_text2brain.json` uses the same relaxed settings as `v5_relaxed_short_query_tags`: unfrozen encoder, `brain_masked_peak_weighted_mse_corr`, `peak_weight` 10, and `corr_weight` 0.01. Five-seed HCP/IBC scores are under `outputs/external_benchmark/v6_relaxed_more_papers/`.

Two seed-42 ablations keep that recipe and change one training-text setting:

- `v6_relaxed_more_papers_shuffle_train_text` — `shuffle_train_text` is true. Each training map is paired with text from another paper. Validation and test stay on the original sentences.
- `v6_relaxed_more_papers_no_text_variants` — `use_text_variants` is false. Training uses the original sentence only.

**How to run the ablations**

```bash
python scripts/run_experiments.py \
  --experiments configs/experiments_v6_text2brain.json \
  --only v6_relaxed_more_papers_shuffle_train_text,v6_relaxed_more_papers_no_text_variants \
  --seeds 42 \
  --keep-alive

.venv/bin/python -m src.benchmark.run \
  --our-run outputs/text2brain/v6_relaxed_more_papers_shuffle_train_text/seed42

.venv/bin/python -m src.benchmark.run \
  --our-run outputs/text2brain/v6_relaxed_more_papers_no_text_variants/seed42
```

**Five-seed HCP/IBC means, seeds 42–46**

| Metric | v6 Exp2Brain | Text2Brain | v5 Exp2Brain |
|---|---:|---:|---:|
| Dice AUC, all 47 | 0.1044 ± 0.0016 | 0.0998 | 0.1019 ± 0.0039 |
| Dice AUC, 21 reliable | 0.1088 ± 0.0018 | 0.1040 | 0.1037 ± 0.0041 |
| Pearson *r*, all | 0.286 ± 0.006 | 0.274 | 0.273 ± 0.021 |
| Pearson *r*, reliable | 0.326 ± 0.010 | 0.318 | 0.296 ± 0.023 |
| Pairwise accuracy | 0.651 ± 0.027 | 0.637 | 0.628 ± 0.010 |
| Between-query correlation | 0.608 ± 0.047 | 0.625 | 0.604 ± 0.016 |

Paired Dice intervals use the 47 seed-averaged contrast differences:

- v6 versus Text2Brain: +0.0046, 95% interval [0.0010, 0.0082]
- v6 versus v5: +0.0025, 95% interval [-0.0007, 0.0056]

**Pre-registered claims**

- Dice beats Text2Brain: met. All five seeds win, Holm Wilcoxon *p* = 0.019
- Pairwise closes the gap with Text2Brain: met (`closed_the_gap`). Bootstrap difference +0.018, 95% interval [-0.033, 0.060]
- Between-query correlation below 0.70: met. Mean 0.608
