# SciStyleBench Dataset

SciStyleBench is a benchmark dataset designed for evaluating and analyzing scientific writing style generation and transformation. The dataset provides curated scientific literature candidates, human annotation data, and experimental resources across multiple academic domains.

## Dataset Structure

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
    │   ├── human_annotation_source10_variants150_scored.csv
    │   └── README.md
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
    │   ├── fetch_manifest.json
    │   └── README.md
    │
    └── main_experiment/
        │
        ├── manifest.json
        ├── source_ideas.csv
        ├── variant_items_15class.csv
        ├── README.md
        │
        └── backgrounds/
            ├── literature_pool_manifest.json
            ├── stage2_fixed_domain_contexts.json
            └── stage3_direct_contexts_table1.json
```

## Dataset Components

### 1. Calibration Data

The `calibration/` directory contains human annotation resources used for evaluation calibration and score analysis.

Files:

- `human_annotation_source10_variants150.csv`
  - Human annotation results for source samples and generated variants.

- `human_annotation_source10_variants150_scored.csv`
  - Simulated scoring results for annotation analysis.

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

The model-agnostic evaluation scripts are in [`evaluation/`](evaluation/). They prepare blind judge prompts for the three background stages and compute SBI, SRR, and AWR from CSV or JSONL judge outputs. See [`evaluation/README.md`](evaluation/README.md) for the input contract and commands.

