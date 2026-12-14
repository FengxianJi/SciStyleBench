# Source-Disjoint Train/Val/Test Split (`420 / 60 / 120`)

- **File**: `data/splits/split_420_60_120.json`
- **Grouping rule**: All 15 variants (`A/B/C/H = 3/5/3/4`) of each source idea are assigned to the same split (`420` train = `6,300` variants; `60` val = `900` variants; `120` test = `1,800` variants; **0 source overlap**).
- **Historical note**: An earlier pre-rebuttal split had a 4-source overlap between training and evaluation. That legacy split is preserved separately in internal experiment logs and is **not** merged with this clean `420/60/120` held-out split.

Verify locally:
```bash
python scripts/create_source_disjoint_split.py --verify-only
```
