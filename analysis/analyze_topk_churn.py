#!/usr/bin/env python3
"""Top-K Membership Churn Rate (MCR) analysis comparing Direct vs Extractor (stdlib-only).

Uses the A3_Plain_Core counterfactual rank definition:
for each source idea i and each non-A3 variant v, replaces idea i's A3_Plain_Core
score with its variant v score while holding all other ideas at their A3_Plain_Core
scores, and records whether idea i enters or exits the Top-K set.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import compute_metrics as cm  # noqa: E402


def compute_topk_churn(
    index: dict[tuple[str, str, int, str], float],
    ks: list[int],
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    groups = sorted({(k[2], k[3]) for k in index})
    for stage, judge in groups:
        plain_scores = {
            k[0]: v
            for k, v in index.items()
            if k[1] == cm.PLAIN and k[2] == stage and k[3] == judge
        }
        if len(plain_scores) < 2:
            continue
        base_ranked = sorted(plain_scores.items(), key=lambda x: (-x[1], x[0]))
        for k in ks:
            base_topk = {sid for sid, _ in base_ranked[:k]}
            entered = exited = total = 0
            for sid in plain_scores:
                for var in cm.ALL_VARIANTS:
                    if var == cm.PLAIN:
                        continue
                    key = (sid, var, stage, judge)
                    if key not in index:
                        continue
                    total += 1
                    cf_scores = dict(plain_scores)
                    cf_scores[sid] = index[key]
                    cf_topk = {s for s, _ in sorted(cf_scores.items(), key=lambda x: (-x[1], x[0]))[:k]}
                    in_base = sid in base_topk
                    in_cf = sid in cf_topk
                    if not in_base and in_cf:
                        entered += 1
                    elif in_base and not in_cf:
                        exited += 1
            results.append(
                {
                    "judge_model": judge,
                    "stage": stage,
                    "top_k": k,
                    "pool_size": len(plain_scores),
                    "n_comparisons": total,
                    "entered": entered,
                    "exited": exited,
                    "total_changed": entered + exited,
                    "mcr_pct": round(100.0 * (entered + exited) / max(1, total), 4),
                }
            )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute counterfactual Top-K membership churn rate.")
    parser.add_argument("--judge-results", type=Path, required=True, help="Flat CSV/JSONL judge results (Direct or Extractor).")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path.")
    parser.add_argument("--ks", nargs="+", type=int, default=[5, 10, 15, 20, 25, 30])
    args = parser.parse_args()

    rows = cm.read_rows(args.judge_results)
    index, _ = cm.build_index(rows, "score_overall")
    summary = compute_topk_churn(index, args.ks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if summary:
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
    print(f"Wrote {len(summary)} Top-K churn rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
