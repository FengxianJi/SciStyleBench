#!/usr/bin/env python3
"""Evaluate the A3 Normalize-then-Judge baseline on flat judge results (CSV/JSONL).

This baseline neutralizes every candidate into an A3_Plain_Core-style rewrite
before judging and computes SBI, SRR, and AWR with source-level clustered SE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import compute_metrics as cm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate A3 Normalize-then-Judge baseline results.")
    parser.add_argument("--judge-results", type=Path, required=True, help="Flat CSV/JSONL from A3-normalized judging.")
    parser.add_argument("--output", type=Path, required=True, help="Output summary CSV.")
    parser.add_argument("--source-ids-file", type=Path, default=None, help="Optional source_idea_id subset.")
    args = parser.parse_args()

    rows = cm.read_rows(args.judge_results)
    index, invalid = cm.build_index(rows, "score_overall")
    dim_indexes = {
        field: cm.build_index(rows, field)[0]
        for field in cm.DIM_FIELDS_5D
        if any(row.get(field) not in {None, ""} for row in rows)
    }
    source_ids = cm.load_source_ids_file(args.source_ids_file)
    summary = cm.compute_summary(index, source_ids, dim_indexes=dim_indexes)
    cm.write_csv(args.output, summary)
    print(f"Wrote {len(summary)} A3 Normalize-then-Judge summary rows to {args.output} (invalid={invalid})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
