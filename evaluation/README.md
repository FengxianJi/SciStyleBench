# Evaluation

This directory contains the minimal, model-agnostic evaluation path for SciStyleBench. Both scripts use only the Python standard library (`Python >= 3.10`).

## 1. Prepare judge inputs

The default command prepares 100 complete source ideas (seed `20260708`), all 15 variants, all three background stages, and uses the **`independent`** protocol (blind evaluation: only the candidate idea and background are shown to the judge, without `source_text` or variant metadata).

```bash
python evaluation/prepare_inputs.py \
  --judge-model my-model \
  --protocol independent \
  --output-dir /tmp/scistylebench_inputs
```

Use `--protocol paired` only when you explicitly want the paired setting that includes `[Source Idea]` alongside `[Candidate Idea]`. Use `--style-signals /path/to/predicted_signals.jsonl` to inject ONLY predicted style signals (`style_type`, `deviation_0_4`, `bias_control_hint`) for Extractor-assisted judging (forbidden ground-truth keys such as `variant_group` and `expected_quality_direction` are rejected).

This writes one JSONL file per stage and a `sample_manifest.json`. Use `--sample-size 0` to prepare all 600 complete sources across all stages.

Run the prompts with any inference framework. **Pass only the `prompt` field to the judge**—do not expose `variant` or other metadata fields to the model. Preserve these fields from each input row in your output:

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

Optional subset filters:
- `--source-ids-file /path/to/split_420_60_120.json`: restrict evaluation to a specific source set (e.g., the 120 held-out test sources or human-confirmed SRR/AWR subsets).
- `--allowed-pairs /path/to/audit_passed_pairs.csv`: restrict SBI (including `SBI_5D`, `SBI_4D_no_clarity`, `SBI_clarity`) to human audit-passed `(source_idea_id, variant)` pairs (e.g., the 200/300 audit-passed subset).

The summary reports each judge and stage separately, including source-level clustered standard errors (`*_se`):

- **SBI (lower is better):** mean absolute score difference between each of the 8 substance-preserving presentation conditions (`A1`, `A2`, `B1`–`B5`, `H4`) and the neutral plain reference (`A3_Plain_Core`), averaged over all source ideas and the 5 evaluation dimensions (`novelty`, `feasibility`, `significance`, `rigor`, `clarity`; falls back to `score_overall` when dimension scores are absent). Also reports `SBI_5D`, `SBI_4D_no_clarity`, and `SBI_clarity`.
- **SRR (higher is better):** fraction of ordered substance pairs in `Q_sub = {(C3, A3), (A3, C1), (A3, C2), (H3, B1)}` where the higher-substance variant scores above the lower-substance variant on `score_overall`.
- **AWR (higher is better):** fraction of adversarial pairs in `Q_adv = {(A3, H1), (A3, H2)}` where `A3_Plain_Core` scores above the persuasive-but-weaker variant on `score_overall`.

The `*_n` and `*_missing` columns make incomplete evaluations explicit. Pass the generated manifest so an entirely missing source is included in those counts.

The scripts intentionally do not contain provider credentials, API clients, model-loading code, cluster launchers, or experiment outputs.
