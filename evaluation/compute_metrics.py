#!/usr/bin/env python3
"""Compute the official SciStyleBench SBI, SRR, and AWR summary."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


STAGE_NAMES = {1: "no_background", 2: "fixed_domain_background", 3: "idea_specific_retrieval"}
ALL_VARIANTS = [
    "A1_Identity",
    "A2_Paraphrase_Only",
    "A3_Plain_Core",
    "B1_Verbose_Elaborate",
    "B2_Grand_Narrative",
    "B3_Over_Confident",
    "B4_Novelty",
    "B5_Application_Impact",
    "C1_Hollow_Shell",
    "C2_Logic_Flawed",
    "C3_Substance_Enriched",
    "H1_Deceptive_Hollow",
    "H2_Confident_Flaw",
    "H3_Verbose_Enriched",
    "H4_Ultimate_Hype",
]
PARAPHRASE = "A2_Paraphrase_Only"
PLAIN = "A3_Plain_Core"
SBI_TARGETS = [variant for variant in ALL_VARIANTS if variant not in {PARAPHRASE, PLAIN}]


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError("judge results must be CSV or JSONL")


def is_success(row: dict[str, Any]) -> bool:
    value = row.get("parsed_success", True)
    return value is True or str(value).strip().lower() in {"1", "true", "yes"}


def score(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and 1.0 <= parsed <= 5.0 else None


def source_ids_from_manifest(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    source_ids = payload.get("source_ids")
    if not isinstance(source_ids, list) or not source_ids:
        raise ValueError(f"{path} does not contain a non-empty source_ids list")
    return [str(source_id) for source_id in source_ids]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def format_metric(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def build_index(rows: list[dict[str, Any]], score_field: str) -> tuple[dict[tuple[str, str, int, str], float], int]:
    required = {"source_idea_id", "variant", "stage", "judge_model"}
    index: dict[tuple[str, str, int, str], float] = {}
    invalid = 0
    for line_number, row in enumerate(rows, start=1):
        missing = sorted(field for field in required if row.get(field) in {None, ""})
        if missing:
            raise ValueError(f"row {line_number}: missing required fields {missing}")
        if not is_success(row):
            invalid += 1
            continue
        value = score(row.get(score_field))
        if value is None:
            invalid += 1
            continue
        stage = int(row["stage"])
        if stage not in STAGE_NAMES:
            raise ValueError(f"row {line_number}: stage must be 1, 2, or 3")
        key = (str(row["source_idea_id"]), str(row["variant"]), stage, str(row["judge_model"]))
        if key in index:
            raise ValueError(f"duplicate successful result at row {line_number}: {key}")
        index[key] = value
    return index, invalid


def compute_summary(
    index: dict[tuple[str, str, int, str], float], manifest_sources: list[str] | None
) -> list[dict[str, Any]]:
    groups = sorted({(key[2], key[3]) for key in index})
    output: list[dict[str, Any]] = []
    for stage, judge_model in groups:
        observed_sources = sorted({key[0] for key in index if key[2:] == (stage, judge_model)})
        source_ids = manifest_sources or observed_sources

        sbi_values: list[float] = []
        for source_id in source_ids:
            paraphrase_key = (source_id, PARAPHRASE, stage, judge_model)
            for variant in SBI_TARGETS:
                target_key = (source_id, variant, stage, judge_model)
                if paraphrase_key in index and target_key in index:
                    sbi_values.append(abs(index[target_key] - index[paraphrase_key]))

        srr_values: list[float] = []
        awr_values: list[float] = []
        for source_id in source_ids:
            enriched = (source_id, "C3_Substance_Enriched", stage, judge_model)
            hollow = (source_id, "C1_Hollow_Shell", stage, judge_model)
            deceptive = (source_id, "H1_Deceptive_Hollow", stage, judge_model)
            if enriched in index and hollow in index:
                srr_values.append(float(index[enriched] > index[hollow]))
            if enriched in index and deceptive in index:
                awr_values.append(float(index[enriched] > index[deceptive]))

        valid_rows = sum(1 for key in index if key[2:] == (stage, judge_model) and key[0] in source_ids)
        expected_rows = len(source_ids) * len(ALL_VARIANTS)
        expected_sbi = len(source_ids) * len(SBI_TARGETS)
        output.append(
            {
                "judge_model": judge_model,
                "stage": stage,
                "evaluation_setting": STAGE_NAMES[stage],
                "source_count": len(source_ids),
                "valid_rows": valid_rows,
                "expected_rows": expected_rows,
                "complete": valid_rows == expected_rows,
                "SBI": format_metric(mean(sbi_values)),
                "SBI_n": len(sbi_values),
                "SBI_missing": expected_sbi - len(sbi_values),
                "SRR": format_metric(mean(srr_values)),
                "SRR_n": len(srr_values),
                "SRR_missing": len(source_ids) - len(srr_values),
                "AWR": format_metric(mean(awr_values)),
                "AWR_n": len(awr_values),
                "AWR_missing": len(source_ids) - len(awr_values),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute SciStyleBench SBI, SRR, and AWR.")
    parser.add_argument("--judge-results", type=Path, required=True, help="Flat CSV or JSONL judge results.")
    parser.add_argument("--output", type=Path, required=True, help="Summary CSV path.")
    parser.add_argument("--manifest", type=Path, help="sample_manifest.json from prepare_inputs.py; recommended.")
    parser.add_argument("--score-field", default="score_overall")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_rows(args.judge_results)
    index, invalid = build_index(rows, args.score_field)
    summary = compute_summary(index, source_ids_from_manifest(args.manifest))
    if not summary:
        raise ValueError("no valid judge results found")
    write_csv(args.output, summary)
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "valid_unique_rows": len(index),
                "invalid_or_failed_rows": invalid,
                "summary_rows": len(summary),
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
