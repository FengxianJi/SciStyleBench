#!/usr/bin/env python3
"""Create or verify the strict source-level 420/60/120 train/val/test split.

Every source idea and all 15 of its variants stay in exactly one split (0 overlap).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ITEMS = ROOT / "data" / "main_experiment" / "variant_items_15class.csv"
DEFAULT_SPLIT = ROOT / "data" / "splits" / "split_420_60_120.json"


def verify_split(split_path: Path, items_path: Path) -> dict[str, int]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    train = set(payload.get("train_sources") or payload.get("train_source_ids") or payload.get("train") or [])
    val = set(payload.get("val_sources") or payload.get("val_source_ids") or payload.get("val") or [])
    test = set(payload.get("test_sources") or payload.get("test_source_ids") or payload.get("test") or [])
    assert len(train) == 420 and len(val) == 60 and len(test) == 120, (len(train), len(val), len(test))
    assert not (train & val), f"train/val overlap: {len(train & val)}"
    assert not (train & test), f"train/test overlap: {len(train & test)}"
    assert not (val & test), f"val/test overlap: {len(val & test)}"

    counts: dict[str, int] = defaultdict(int)
    with items_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            counts[row["source_idea_id"]] += 1
    all_split_ids = train | val | test
    assert all(counts[sid] == 15 for sid in all_split_ids), "each source must have exactly 15 variants"
    return {
        "train_sources": len(train),
        "val_sources": len(val),
        "test_sources": len(test),
        "train_variants": len(train) * 15,
        "val_variants": len(val) * 15,
        "test_variants": len(test) * 15,
        "source_overlap": 0,
    }


def create_split(items_path: Path, out_path: Path, seed: int) -> dict[str, int]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with items_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped[row["source_idea_id"]].append(row)
    complete = sorted(sid for sid, rows in grouped.items() if len(rows) == 15)
    assert len(complete) == 600, f"expected 600 complete sources, got {len(complete)}"
    rng = random.Random(seed)
    shuffled = list(complete)
    rng.shuffle(shuffled)
    payload = {
        "seed": seed,
        "train_source_ids": sorted(shuffled[:420]),
        "val_source_ids": sorted(shuffled[420:480]),
        "test_source_ids": sorted(shuffled[480:]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return verify_split(out_path, items_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create or verify 420/60/120 source-disjoint split.")
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    result = verify_split(args.split_file, args.items) if args.verify_only else create_split(args.items, args.split_file, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
