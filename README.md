# SciStyleBench

SciStyleBench is the benchmark dataset and evaluation toolkit for *Style Wins, Substance Loses: A Diagnosis of LLM-as-Judge in Idea Generation* (AAAI-27). It evaluates whether LLM-as-Judge systems reward surface writing style over scientific substance across 600 source ideas, 15 controlled style/substance variants (`A/B/C/H` = `3/5/3/4`), and three literature background stages.

## Repository Structure

```
SciStyleBench/
│
├── evaluation/
│   ├── README.md
│   ├── prepare_inputs.py
│   └── compute_metrics.py
│
└── data/
    │
    ├── calibration/
    │   ├── human_annotation_source10_variants150.csv
    │   └── human_annotation_source10_variants150_scored.csv
    │
    ├── literature_candidates/
    │   ├── Astronomy Space Science.jsonl
    │   ├── Biology.jsonl
    │   ├── Chemistry.jsonl
    │   ├── Computer Science.jsonl
    │   ├── Earth Science.jsonl
    │   ├── Economics.jsonl
    │   ├── Law.jsonl
    │   ├── Materials Science.jsonl
    │   ├── Mathematics.jsonl
    │   ├── Medicine.jsonl
    │   ├── Physics.jsonl
    │   └── fetch_manifest.json
    │
    └── main_experiment/
        │
        ├── manifest.json
        ├── source_ideas.csv
        ├── variant_items_15class.csv
        │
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

### 3. Main Experiment Data

The `main_experiment/` directory provides the core benchmark data used for experiments.

Main files:

- `source_ideas.csv`
  - Original scientific ideas or source materials.

- `variant_items_15class.csv`
  - Generated variants with 15 style-related categories.

- `manifest.json`
  - Dataset metadata and experiment configuration.

The `backgrounds/` directory contains contextual information used during benchmark construction:

- Literature pool metadata
- Fixed domain contexts
- Direct context tables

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

## Evaluation

The model-agnostic evaluation scripts are in [`evaluation/`](evaluation/). They prepare blind judge prompts (defaulting to the `independent` protocol without leaking `source_text` or variant metadata, with optional `paired` mode) across the three background stages and compute `SBI`, `SRR`, and `AWR` with source-level clustered standard errors from CSV or JSONL judge outputs. See [`evaluation/README.md`](evaluation/README.md) for the input contract and commands.

