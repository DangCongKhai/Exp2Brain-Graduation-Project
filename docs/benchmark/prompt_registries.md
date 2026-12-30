# Alternative-text external benchmarks

## Long HCP descriptions

`data/external/benchmark/hcp_ibc_contrast_registry_hcp_long.json` contains 27 protocol-based descriptions for the existing HCP group maps. The text was adapted from five task families in [Text2Brain Table 7](https://arxiv.org/pdf/2208.00840#page=18) and the [Barch et al. protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC4011498/). It preserves the contrast ID, direction, HCP map, and IBC metadata from the original registry. This is a project adaptation of the table, with the final input string saved for every contrast.

`outputs/external_benchmark/hcp_long_prompts/` contains the long results and the same-target comparison with the original short labels. The tables combine the previously run frozen Exp2Brain v6 checkpoints (seeds 42–46), official Text2Brain, NeuroQuery, Neurosynth v7, and the corrected training-split mean baseline. The previously defined HCP/IBC reliable subset contributes 11 of the 27 matches. Use `paired_short_to_long.csv` when a method lacks a short-label prediction. One Neurosynth short-label prediction is missing, so that comparison has 26 paired results. All 27 long prompts produced maps for each text-conditioned method. The mean-map baseline repeats the same training-only mean for both styles. The output includes the saved long NIfTI maps and exact checkpoint or release paths.

The significance report is under `outputs/external_benchmark/hcp_long_prompts/SIGNIFICANCE.md`. It includes the unadjusted, two-sided paired-sample *t*-tests, 95% intervals, and separate Holm-adjusted Wilcoxon values for Dice AUC and Pearson, for both the 27 matched contrasts and the 11 reliable matches. The report also tests Exp2Brain's long and short descriptions on the same targets.

Rebuild the paired tables and figures from the saved scores.

```bash
.venv/bin/python -m scripts.report_long_prompt_benchmark \
  --benchmark-dir outputs/external_benchmark/hcp_long_prompts
```

## IBC paraphrase registry

`data/external/benchmark/hcp_ibc_contrast_registry_ibc_paraphrase.json` contains one manually written paraphrase per original short benchmark query. All 47 HCP contrast IDs and reference fields are retained. Of those, 38 have an IBC reference. Only `query_text` changes. The standard registry remains the source for the original labels. No paraphrase scores are included in this benchmark.

Run the paraphrase registry later with an isolated output directory to preserve the standard benchmark reports.

```bash
NUMBA_CACHE_DIR=/tmp/exp2brain-prompt-numba \
MPLCONFIGDIR=/tmp/exp2brain-prompt-mpl \
.venv/bin/python -m src.benchmark.run \
  --registry data/external/benchmark/hcp_ibc_contrast_registry_ibc_paraphrase.json \
  --our-run outputs/text2brain/v6_relaxed_more_papers/seed42 \
  --our-checkpoint best-corr \
  --output-dir outputs/external_benchmark/ibc_paraphrase/seed42
```

## Training-split mean-map baseline

The corrected mean uses the stored Gaussian maps selected by each run’s training split. The five-seed tests average Exp2Brain scores across seeds within each HCP contrast before testing. The same query-independent mean is scored on all targets in the applicable registry.

| Version | Prompts | Targets | Reliable | Mean Dice AUC | Reliable Dice AUC | Paired t p vs mean | Holm Wilcoxon p |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v5 | Short | 47 | 21 | 0.07753 | 0.08140 | 6.83×10⁻¹¹ | 2.75×10⁻⁹ |
| v6 | Short | 47 | 21 | 0.07729 | 0.08068 | 3.98×10⁻¹² | 2.81×10⁻¹⁰ |
| v6 | Long | 27 | 11 | 0.07073 | 0.07637 | 6.04×10⁻⁶ | 9.07×10⁻⁵ |
