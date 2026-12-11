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

Current local export: full local LLM rewrite, task-frame variety, soft include cues, and fidelity that only rejects an empty sentence. Recheck left `fallback_text` empty, so training uses the rewritten `text`.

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

Optional variants of every block sentence, including val and test blocks, so a later split seed already has paraphrases. Training samples one variant per train item. Val and test stay on the original `text`.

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
