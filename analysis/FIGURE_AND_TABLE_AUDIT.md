# Figure & Table Camera-Ready Audit

This audit documents the verified alignment of Figures 1–4 and Table 1 for the AAAI-27 Camera-Ready release.

## 1. Table 1 & Figure 4 Alignment
- **Authoritative Source**: `analysis/tables/table1_recomputed_clustered_se.csv` (72 cells, 100 sources/cell, source-level clustered SE replacing legacy `p(1-p)` variance subscripts).
- **Verified Figure 4 Fixes** (`analysis/figures/figure4_aligned.{pdf,png}`, `analysis/plot_fig4_aligned.py`):
  - No-background `Llama-3.1-8B` AWR: **Direct `0.010` -> Extractor `0.990`** (exact match to Table 1).
  - No-background `OpenReviewer` SRR: **Direct `0.160` -> Extractor `0.370`** (replaces legacy `0.77 -> 0.37` error).
  - Fixed-domain `OpenReviewer` Extractor: `SBI = 0.095`, `SRR = 0.400`, `AWR = 0.530`.

## 2. Figure 1 (Top-K Membership Churn) Scope & Denominator
- **Exact Denominator**: `n_variant_comparisons = 104,986` counterfactual variant comparisons.
- **Reference Baseline**: `A3_Plain_Core` (counterfactual rank replaces one idea's plain score with its variant score while holding the other 99 ideas in the plain pool).
- **Scope**:
  - **6 Judge Models**: `AI-Scientist-Llama3.1-8B` (16,800), `DeepSeek` (16,800), `Llama-3.1-8B` (16,800), `OpenReviewer` (16,800), `Qwen3.5-27B` (16,800), `Qwen3.5-4B` (20,986).
  - **5 Judge Methods**: `Direct` (25,200), `LLM Style Injection` (25,200), `Style-CoT` (25,200), `Trained Style Extractor (KL)` (25,200), `Trained Style Extractor (SFT)` (4,186).
  - **3 Background Stages**: Stage 1 (35,000), Stage 2 (35,000), Stage 3 (34,986).
  - **4 Variant Groups**: `A` (14,998), `B` (37,495), `C` (22,497), `H` (29,996).

## 3. Figure 2 (Taxonomy & Pipeline Overview)
- **Variant Count**: Total variants per source idea = **15** (`A/B/C/H = 3/5/3/4`), correcting the earlier "12 units" caption typo and aligning panel labels.

## 4. Figure 3 (SciStyleExtractor Training Architecture)
- **Verified Architecture** (`analysis/figures/figure3_architecture.{pdf,png}`):
  - **Teacher**: Frozen `Qwen3.5-27B` providing top-64 next-token probabilities (`T=1.0`).
  - **Student**: `Qwen3.5-4B` with **LoRA-only updates** (`CE=1.0`, `KL=0.1`, `trace/JSON=0.5/1.0`, 2k pairs, 2 epochs, SFT init).
  - **Judge**: Completely **frozen**; receives discrete predicted style signals at inference time with **no gradient backpropagation** through discrete text or the Judge.
