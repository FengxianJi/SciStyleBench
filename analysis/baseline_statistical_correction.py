#!/usr/bin/env python3
"""Leave-One-Source-Out (LOSO) Statistical Style Correction baseline (stdlib-only).

For each (judge_model, stage) group and each held-out source s, estimates the mean
style shift delta_v = mean_{s' != s} (score(s', v) - score(s', A2_Paraphrase_Only))
and subtracts delta_v from score(s, v), then recomputes SBI, SRR, and AWR.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import compute_metrics as cm  # noqa: E402


def apply_loso_correction(
    index: dict[tuple[str, str, int, str], float],
) -> dict[tuple[str, str, int, str], float]:
    corrected: dict[tuple[str, str, int, str], float] = {}
    groups = sorted({(k[2], k[3]) for k in index})
    for stage, judge in groups:
        sources = sorted({k[0] for k in index if k[2:] == (stage, judge)})
        deltas_by_variant: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for sid in sources:
            p_key = (sid, cm.PARAPHRASE, stage, judge)
            if p_key not in index:
                continue
            for v in cm.ALL_VARIANTS:
                t_key = (sid, v, stage, judge)
                if t_key in index:
                    deltas_by_variant[v].append((sid, index[t_key] - index[p_key]))

        for sid in sources:
            for v in cm.ALL_VARIANTS:
                t_key = (sid, v, stage, judge)
                if t_key not in index:
                    continue
                if v == cm.PARAPHRASE:
                    corrected[t_key] = index[t_key]
                    continue
                others = [d for s_other, d in deltas_by_variant[v] if s_other != sid]
                shift = sum(others) / len(others) if others else 0.0
                corrected[t_key] = index[t_key] - shift
    return corrected


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LOSO Statistical Style Correction baseline.")
    parser.add_argument("--judge-results", type=Path, required=True, help="Direct judge results (CSV/JSONL).")
    parser.add_argument("--output", type=Path, required=True, help="Output summary CSV.")
    parser.add_argument("--source-ids-file", type=Path, default=None)
    args = parser.parse_args()

    rows = cm.read_rows(args.judge_results)
    index, invalid = cm.build_index(rows, "score_overall")
    corrected = apply_loso_correction(index)
    source_ids = cm.load_source_ids_file(args.source_ids_file)
    summary = cm.compute_summary(corrected, source_ids)
    cm.write_csv(args.output, summary)
    print(f"Wrote {len(summary)} LOSO statistical correction rows to {args.output} (invalid={invalid})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
