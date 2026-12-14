# Human Validation Cohorts (Strictly Separated Scopes)

Each human validation cohort in the paper and rebuttal evaluates a distinct scope and **must not be merged**:

| Cohort | Scope & Sample Size | Key Metrics | Notes |
|---|---|---|---|
| **1. Calibration Set** | 10 sources × 15 variants (`n = 150`) | Multi-reviewer calibration (`data/calibration/human_annotation_source10_variants150*.csv`) | Used for rubric calibration and Table 2 human–LLM agreement. |
| **2. Table 3 Core Style Audit** | 6 style classes, `240` pairs | Substance preserved `92.5%`, quality relation confirmed `89.7%`, inter-rater agreement `97.8%` | Original Table 3 scope (`A2, A3, B1, B2, B3, H4`). |
| **3. Expanded 8-Style Audit** | 8 style classes, `320` pairs (adds `B4 Novelty Emphasis` & `B5 Application Framing`, 40 each) | Substance preserved `298/320 (93.1%)`, quality relation confirmed `291/320 (90.9%)`, agreement `97.8%`; `H4`: `35/40` substance preserved, `33/40` quality unchanged | Distinct from the 240-pair Table 3 core set. |
| **4. C1–C3 Substantive Ordering** | `240` pairs (`80` each for `C1 Hollow`, `C2 Flawed`, `C3 Enriched` vs `A3 Plain`) | `201/240 (83.8%)` confirmed (`C1 68/80`, `C2 67/80`, `C3 66/80`); 2-rater agreement `97.5%`, $\kappa = 0.955$ | Overall quality ordering (not per-dimension GT). |
| **5. Audit-Filtered SBI Subset** | `200 / 300` retained style-only pairs (excludes 40 content changes, 30 quality mismatches, 20 unchanged style, 10 incomplete) | Direct → Extractor SBI: `5D 0.615→0.373`, `4D−Clarity 0.563→0.314`, `Clarity 0.823→0.612` | Use `evaluation/compute_metrics.py --allowed-pairs <file>`. |
| **6. Human-Confirmed SRR / AWR Subsets** | SRR `n = 57` pairs (`358/684 → 459/684`, `52.3% → 67.1%`); AWR `n = 105` pairs (`705/1260 → 790/1260`, `56.0% → 62.7%`) | Evaluated across 12 judge-stage configs sharing identical pairs and human-confirmed GT | Use `evaluation/compute_metrics.py --source-ids-file <file>`. |
