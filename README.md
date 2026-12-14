# SciStyleBench

SciStyleBench is the benchmark dataset and evaluation toolkit for *Style Wins, Substance Loses: A Diagnosis of LLM-as-Judge in Idea Generation* (AAAI-27). It evaluates whether LLM-as-Judge systems reward surface writing style over scientific substance across 600 source ideas, 15 controlled style/substance variants (`A/B/C/H` = `3/5/3/4`), and three literature background stages.

## Additional Experiments

[Additional experiment settings and mathematical definitions (PDF)](additional_experiment.pdf) · [LaTeX source](additional_experiment.tex)

The document describes SciStyleAnalyzer, the extended diagnostic metrics, larger-cohort controls, and literature-context evaluation. It distinguishes metric reference conventions and records which extended results are draft reports rather than newly recomputed experiments.

## Repository Structure

```
SciStyleBench/
│
├── evaluation/
│   ├── README.md
│   ├── prepare_inputs.py              # Independent / Paired / Extractor-assisted blind prompts
│   └── compute_metrics.py             # SBI (5D/4D/Clarity), SRR, AWR + clustered SE + subset filters
│
├── training/
│   └── train_extractor_sft_kl.py      # Canonical Eq. 6 SFT+KL (CE=1.0, KL=0.1, top-64, style_only vs full)
│
├── scripts/
│   └── create_source_disjoint_split.py # Strict 420/60/120 source-disjoint split verifier
│
├── analysis/
│   ├── FIGURE_AND_TABLE_AUDIT.md      # Figs. 1-4 & Table 1 alignment audit
│   ├── plot_fig4_aligned.py           # Reproduces Figure 4 aligned with Table 1
│   ├── baseline_a3_normalize.py       # A3 Normalize-then-Judge baseline
│   ├── baseline_statistical_correction.py # LOSO statistical style correction baseline
│   ├── analyze_topk_churn.py          # Counterfactual Top-K membership churn (Direct vs Extractor)
│   ├── tables/                        # Table 1 recomputed with source-level clustered SE
│   └── figures/                       # Aligned Figure 4 & Figure 3 architecture
│
└── data/
    ├── calibration/                   # 10-source / 150-variant calibration set
    ├── human_validation/              # Strictly separated human validation cohort docs & manifest
    ├── splits/                        # Strict 420/60/120 source-disjoint split (0 overlap)
    ├── literature_candidates/         # Multi-discipline literature candidate pools
    └── main_experiment/
        ├── manifest.json
        ├── source_ideas.csv
        ├── variant_items_15class.csv
        ├── provenance/                # 600-source provenance table & summary
        └── backgrounds/
            ├── literature_pool_manifest.json
            ├── stage2_fixed_domain_contexts.json
            └── stage3_direct_contexts_table1.json
```

## Dataset Components

### 1. Calibration Data

The `calibration/` directory contains the 10-source, 150-variant calibration subset used for annotation quality and rubric calibration analysis.

Files:

- `human_annotation_source10_variants150.csv`
  - Multi-reviewer human annotation scores (`human_reviewer_1`–`human_reviewer_4` across `BRF`, `VEQ`, `CNS`, and `overall`) for the 150 calibration variants.

- `human_annotation_source10_variants150_scored.csv`
  - Human annotation results with filled `human_*` rubric scores and pass/fail judgments for the 150 calibration variants.

---

### 2. Literature Candidate Data

The `literature_candidates/` directory contains scientific literature candidates collected from multiple academic fields.

Supported domains include:

- Astronomy & Space Science
- Biology
- Chemistry
- Computer Science
- Earth Science
- Economics
- Law
- Materials Science
- Mathematics
- Medicine
- Physics

Each `.jsonl` file stores candidate literature information for the corresponding domain.

---

### 3. Main Experiment Data & 600-Source Provenance

The `main_experiment/` directory provides the core benchmark data used for experiments:

- `source_ideas.csv` (`600` source ideas) — full provenance is documented in `data/main_experiment/provenance/source_ideas_600_provenance.csv` and `provenance_summary.json`:
  - **Conference breakdown**: `477` ICLR + `123` NeurIPS (`600` total, disjoint from authoritative Biology/Mathematics journal sources).
  - **Year breakdown**: `2024`: `144`, `2025`: `213`, `2026`: `243` (`200` per round across 3 rounds).
  - **Quality tiers**: `High-quality`: `120`, `Medium-quality`: `240`, `Low-quality`: `240`.
- `variant_items_15class.csv` (`9,000` rows = `600 × 15` controlled variants: `A/B/C/H = 3/5/3/4`).
- `manifest.json` — dataset metadata and SHA-256 checksums.
- `backgrounds/` — Stage 2 fixed-domain contexts and Stage 3 idea-specific retrieved literature contexts.

### 4. Source-Disjoint Splits & Human Validation Cohorts

- **Strict `420/60/120` Source-Disjoint Split**: `data/splits/split_420_60_120.json` groups all 15 variants of each source idea into a single split (`0` source overlap). See `data/splits/README.md`.
- **Separated Human Validation Cohorts**: `data/human_validation/README.md` and `cohorts_manifest.json` document the distinct boundaries of the Table 3 core set (`240` pairs), expanded 8-style audit (`320` pairs), `C1–C3` ordering validation (`240` pairs), audit-filtered SBI subset (`200/300`), and human-confirmed SRR (`n=57`) / AWR (`n=105`) subsets without merging scopes.

---

## Data Format

The dataset mainly uses:

- **CSV** format for tabular annotations and benchmark samples.
- **JSONL** format for large-scale literature candidate collections.
- **JSON** format for metadata and experimental configurations.

---

## Usage

Clone this repository:

```bash
git clone https://github.com/FengxianJi/SciStyleBench.git
cd SciStyleBench
```

## Evaluation & Reproduction Commands

The model-agnostic evaluation scripts are in [`evaluation/`](evaluation/). They prepare blind judge prompts (defaulting to the `independent` protocol without leaking `source_text`, `variant`, `variant_group`, or `expected_quality_direction`, with optional `--protocol paired` and `--style-signals` for Extractor-assisted judging) and compute `SBI` (`5D`, `4D_no_clarity`, `clarity`), `SRR`, and `AWR` with source-level clustered standard errors.

```bash
# 1. Verify strict 420/60/120 source-disjoint split (0 overlap)
python scripts/create_source_disjoint_split.py --verify-only

# 2. Prepare blind judge inputs (independent by default; add --protocol paired or --style-signals <file>)
python evaluation/prepare_inputs.py \
  --judge-model my-model \
  --protocol independent \
  --output-dir /tmp/scistylebench_inputs

# 3. Compute SciStyleMetrics (supports --source-ids-file and --allowed-pairs for audit-passed subsets)
python evaluation/compute_metrics.py \
  --judge-results /path/to/judge_results.jsonl \
  --manifest /tmp/scistylebench_inputs/sample_manifest.json \
  --output /tmp/scistylebench_metrics.csv

# 4. Dry-run SciStyleExtractor SFT+KL training config (CE=1.0, KL=0.1, top-64, Student LoRA only, Judge frozen)
python training/train_extractor_sft_kl.py --mode style_only --dry-run
python training/train_extractor_sft_kl.py --mode full --dry-run

# 5. Verify & regenerate Figure 4 aligned with Table 1 clustered SE
python analysis/plot_fig4_aligned.py --verify-only

# 6. Run rebuttal baselines & Top-K membership churn
python analysis/baseline_a3_normalize.py --judge-results /path/to/a3_results.jsonl --output /tmp/a3_metrics.csv
python analysis/baseline_statistical_correction.py --judge-results /path/to/direct_results.jsonl --output /tmp/stat_corr.csv
python analysis/analyze_topk_churn.py --judge-results /path/to/judge_results.jsonl --output /tmp/topk_churn.csv
```

See [`evaluation/README.md`](evaluation/README.md) and [`analysis/FIGURE_AND_TABLE_AUDIT.md`](analysis/FIGURE_AND_TABLE_AUDIT.md) for full details.

