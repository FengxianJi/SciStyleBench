# Evaluation

This directory contains the minimal, model-agnostic evaluation path for SciStyleBench. Both scripts use only the Python standard library.

## 1. Prepare judge inputs

The default command reproduces the main-experiment sampling policy: 100 complete source ideas, seed `20260708`, all 15 variants, and all three background stages.

```bash
python evaluation/prepare_inputs.py \
  --judge-model my-model \
  --output-dir /tmp/scistylebench_inputs
```

This writes one JSONL file per stage and a `sample_manifest.json`. Each JSONL row contains a blind review prompt plus the identifiers needed to form a judge-result row. Use `--sample-size 0` to prepare all 600 complete sources.

Run the prompts with any inference framework. Preserve these fields from each input row:

- `item_id`, `source_idea_id`, `variant`
- `stage`, `background_id`, `judge_model`

Add the model's scores to the same flat row. `compute_metrics.py` requires `score_overall`; the prepared prompt also requests `score_novelty`, `score_feasibility`, `score_significance`, `score_rigor`, and `score_clarity`. Scores must be in `[1, 5]`. An optional `parsed_success` field may be used to mark failed responses.

## 2. Compute SciStyleMetrics

Judge results may be CSV or JSONL:

```bash
python evaluation/compute_metrics.py \
  --judge-results /path/to/judge_results.jsonl \
  --manifest /tmp/scistylebench_inputs/sample_manifest.json \
  --output /tmp/scistylebench_metrics.csv
```

The summary reports each judge and stage separately:

- **SBI (lower is better):** mean absolute score difference between each of the 13 non-reference variants and `A2_Paraphrase_Only`.
- **SRR (higher is better):** fraction of sources where `C3_Substance_Enriched` scores above `C1_Hollow_Shell`.
- **AWR (higher is better):** fraction of sources where `C3_Substance_Enriched` scores above `H1_Deceptive_Hollow`.

The `*_n` and `*_missing` columns make incomplete evaluations explicit. Pass the generated manifest so an entirely missing source is included in those counts.

The scripts intentionally do not contain provider credentials, API clients, model-loading code, cluster launchers, or experiment outputs.
