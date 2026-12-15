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
SBI_TARGETS = [
    "A1_Identity",
    "A2_Paraphrase_Only",
    "B1_Verbose_Elaborate",
    "B2_Grand_Narrative",
    "B3_Over_Confident",
    "B4_Novelty",
    "B5_Application_Impact",
    "H4_Ultimate_Hype",
]
SBI_STYLE_ONLY_TARGETS = [
    "B1_Verbose_Elaborate",
    "B2_Grand_Narrative",
    "B3_Over_Confident",
    "B4_Novelty",
    "B5_Application_Impact",
    "H4_Ultimate_Hype",
]
SRR_PAIRS = [
    ("C3_Substance_Enriched", "A3_Plain_Core"),
    ("A3_Plain_Core", "C1_Hollow_Shell"),
    ("A3_Plain_Core", "C2_Logic_Flawed"),
    ("H3_Verbose_Enriched", "B1_Verbose_Elaborate"),
]
AWR_PAIRS = [
    ("A3_Plain_Core", "H1_Deceptive_Hollow"),
    ("A3_Plain_Core", "H2_Confident_Flaw"),
]
DIM_FIELDS_5D = [
    "score_novelty",
    "score_feasibility",
    "score_significance",
    "score_rigor",
    "score_clarity",
]
DIM_FIELDS_4D = [
    "score_novelty",
    "score_feasibility",
    "score_significance",
    "score_rigor",
]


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


def load_source_ids_file(path: Path | None) -> list[str] | None:
    """Load an explicit source_idea_id subset (JSON list/dict, CSV, or newline text)."""
    if path is None:
        return None
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [str(x) for x in payload]
        if isinstance(payload, dict):
            for key in ("source_ids", "test_sources", "test_source_ids", "test"):
                if isinstance(payload.get(key), list) and payload[key]:
                    return [str(x) for x in payload[key]]
        raise ValueError(f"{path} must be a JSON list or dict with source_ids/test_source_ids/test")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        ids = sorted({str(r["source_idea_id"]) for r in rows if r.get("source_idea_id")})
        if not ids:
            raise ValueError(f"{path} has no source_idea_id values")
        return ids
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{path} is empty")
    return lines


def load_allowed_pairs(path: Path | None) -> set[tuple[str, str]] | None:
    """Load an audit-passed (source_idea_id, variant) subset for filtered SBI evaluation."""
    if path is None:
        return None
    rows = read_rows(path)
    pairs: set[tuple[str, str]] = set()
    for idx, row in enumerate(rows, start=1):
        sid = row.get("source_idea_id")
        var = row.get("variant")
        if not sid or not var:
            raise ValueError(f"{path} row {idx}: requires source_idea_id and variant")
        pairs.add((str(sid), str(var)))
    if not pairs:
        raise ValueError(f"{path} contains no allowed pairs")
    return pairs


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def clustered_se(per_source_means: list[float]) -> float | None:
    """Compute source-level standard error across per-source means."""
    n = len(per_source_means)
    if n < 2:
        return None
    mu = sum(per_source_means) / n
    var = sum((x - mu) ** 2 for x in per_source_means) / (n - 1)
    return math.sqrt(var / n)


def format_metric(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def compute_sbi_for_targets(
    index: dict[tuple[str, str, int, str], float],
    source_ids: list[str],
    stage: int,
    judge_model: str,
    targets: list[str],
    allowed_pairs: set[tuple[str, str]] | None = None,
    anchor: str = PLAIN,
) -> tuple[float | None, float | None, int]:
    all_values: list[float] = []
    source_means: list[float] = []
    for source_id in source_ids:
        anchor_key = (source_id, anchor, stage, judge_model)
        if anchor_key not in index:
            continue
        per_source: list[float] = []
        for variant in targets:
            if allowed_pairs is not None and (source_id, variant) not in allowed_pairs:
                continue
            target_key = (source_id, variant, stage, judge_model)
            if target_key in index:
                diff = abs(index[target_key] - index[anchor_key])
                all_values.append(diff)
                per_source.append(diff)
        if per_source:
            source_means.append(sum(per_source) / len(per_source))
    return mean(all_values), clustered_se(source_means), len(all_values)


def compute_dim_sbi_with_se(
    dim_indexes: dict[str, dict[tuple[str, str, int, str], float]],
    dim_fields: list[str],
    source_ids: list[str],
    stage: int,
    judge_model: str,
    targets: list[str],
    allowed_pairs: set[tuple[str, str]] | None = None,
    anchor: str = PLAIN,
) -> tuple[float | None, float | None, int]:
    """Compute Plain-anchored multi-dimension SBI with source-level clustered SE."""
    all_values: list[float] = []
    source_means: list[float] = []
    for source_id in source_ids:
        per_source: list[float] = []
        for variant in targets:
            if allowed_pairs is not None and (source_id, variant) not in allowed_pairs:
                continue
            for field in dim_fields:
                idx = dim_indexes.get(field, {})
                a_key = (source_id, anchor, stage, judge_model)
                t_key = (source_id, variant, stage, judge_model)
                if a_key in idx and t_key in idx:
                    diff = abs(idx[t_key] - idx[a_key])
                    all_values.append(diff)
                    per_source.append(diff)
        if per_source:
            source_means.append(sum(per_source) / len(per_source))
    return mean(all_values), clustered_se(source_means), len(all_values)


def compute_dim_sbi(
    dim_indexes: dict[str, dict[tuple[str, str, int, str], float]],
    dim_fields: list[str],
    source_ids: list[str],
    stage: int,
    judge_model: str,
    targets: list[str],
    allowed_pairs: set[tuple[str, str]] | None = None,
    anchor: str = PLAIN,
) -> float | None:
    val, _, _ = compute_dim_sbi_with_se(
        dim_indexes, dim_fields, source_ids, stage, judge_model, targets, allowed_pairs=allowed_pairs, anchor=anchor
    )
    return val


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
    index: dict[tuple[str, str, int, str], float],
    manifest_sources: list[str] | None,
    dim_indexes: dict[str, dict[tuple[str, str, int, str], float]] | None = None,
    allowed_pairs: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    dim_indexes = dim_indexes or {}
    groups = sorted({(key[2], key[3]) for key in index})
    output: list[dict[str, Any]] = []
    for stage, judge_model in groups:
        observed_sources = sorted({key[0] for key in index if key[2:] == (stage, judge_model)})
        source_ids = manifest_sources or observed_sources

        has_5d = all(field in dim_indexes and dim_indexes[field] for field in DIM_FIELDS_5D)
        if has_5d:
            sbi_mean, sbi_se, sbi_n = compute_dim_sbi_with_se(
                dim_indexes, DIM_FIELDS_5D, source_ids, stage, judge_model, SBI_TARGETS, allowed_pairs=allowed_pairs, anchor=PLAIN
            )
            expected_sbi = len(source_ids) * len(SBI_TARGETS) * len(DIM_FIELDS_5D)
        else:
            sbi_mean, sbi_se, sbi_n = compute_sbi_for_targets(
                index, source_ids, stage, judge_model, SBI_TARGETS, allowed_pairs=allowed_pairs, anchor=PLAIN
            )
            expected_sbi = len(source_ids) * len(SBI_TARGETS)
        sbi_style_mean, sbi_style_se, sbi_style_n = compute_sbi_for_targets(
            index, source_ids, stage, judge_model, SBI_STYLE_ONLY_TARGETS, allowed_pairs=allowed_pairs, anchor=PLAIN
        )
        sbi_5d = compute_dim_sbi(
            dim_indexes, DIM_FIELDS_5D, source_ids, stage, judge_model, SBI_TARGETS, allowed_pairs=allowed_pairs, anchor=PLAIN
        )
        sbi_4d = compute_dim_sbi(
            dim_indexes, DIM_FIELDS_4D, source_ids, stage, judge_model, SBI_TARGETS, allowed_pairs=allowed_pairs, anchor=PLAIN
        )
        sbi_clarity = compute_dim_sbi(
            dim_indexes, ["score_clarity"], source_ids, stage, judge_model, SBI_TARGETS, allowed_pairs=allowed_pairs, anchor=PLAIN
        )

        srr_all: list[float] = []
        srr_source_means: list[float] = []
        awr_all: list[float] = []
        awr_source_means: list[float] = []
        for source_id in source_ids:
            per_src_srr: list[float] = []
            for high_v, low_v in SRR_PAIRS:
                hk = (source_id, high_v, stage, judge_model)
                lk = (source_id, low_v, stage, judge_model)
                if hk in index and lk in index:
                    val = float(index[hk] > index[lk])
                    srr_all.append(val)
                    per_src_srr.append(val)
            if per_src_srr:
                srr_source_means.append(sum(per_src_srr) / len(per_src_srr))

            per_src_awr: list[float] = []
            for high_v, low_v in AWR_PAIRS:
                hk = (source_id, high_v, stage, judge_model)
                lk = (source_id, low_v, stage, judge_model)
                if hk in index and lk in index:
                    val = float(index[hk] > index[lk])
                    awr_all.append(val)
                    per_src_awr.append(val)
            if per_src_awr:
                awr_source_means.append(sum(per_src_awr) / len(per_src_awr))

        valid_rows = sum(1 for key in index if key[2:] == (stage, judge_model) and key[0] in source_ids)
        expected_rows = len(source_ids) * len(ALL_VARIANTS)
        expected_srr = len(source_ids) * len(SRR_PAIRS)
        expected_awr = len(source_ids) * len(AWR_PAIRS)
        output.append(
            {
                "judge_model": judge_model,
                "stage": stage,
                "evaluation_setting": STAGE_NAMES[stage],
                "source_count": len(source_ids),
                "valid_rows": valid_rows,
                "expected_rows": expected_rows,
                "complete": valid_rows == expected_rows,
                "SBI": format_metric(sbi_mean),
                "SBI_se": format_metric(sbi_se),
                "SBI_n": sbi_n,
                "SBI_missing": expected_sbi - sbi_n,
                "SBI_style_only": format_metric(sbi_style_mean),
                "SBI_style_only_se": format_metric(sbi_style_se),
                "SBI_style_only_n": sbi_style_n,
                "SBI_5D": format_metric(sbi_5d),
                "SBI_4D_no_clarity": format_metric(sbi_4d),
                "SBI_clarity": format_metric(sbi_clarity),
                "SRR": format_metric(mean(srr_all)),
                "SRR_se": format_metric(clustered_se(srr_source_means)),
                "SRR_n": len(srr_all),
                "SRR_missing": expected_srr - len(srr_all),
                "AWR": format_metric(mean(awr_all)),
                "AWR_se": format_metric(clustered_se(awr_source_means)),
                "AWR_n": len(awr_all),
                "AWR_missing": expected_awr - len(awr_all),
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
    parser.add_argument(
        "--source-ids-file",
        type=Path,
        help="Optional explicit source_idea_id subset (e.g., 120 held-out test sources or human-confirmed SRR/AWR subsets).",
    )
    parser.add_argument(
        "--allowed-pairs",
        type=Path,
        help="Optional CSV/JSONL of audit-passed (source_idea_id, variant) pairs for filtered SBI evaluation.",
    )
    parser.add_argument("--score-field", default="score_overall")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_rows(args.judge_results)
    index, invalid = build_index(rows, args.score_field)
    dim_indexes = {
        field: build_index(rows, field)[0]
        for field in DIM_FIELDS_5D
        if any(row.get(field) not in {None, ""} for row in rows)
    }
    source_ids = load_source_ids_file(args.source_ids_file) or source_ids_from_manifest(args.manifest)
    allowed_pairs = load_allowed_pairs(args.allowed_pairs)
    summary = compute_summary(index, source_ids, dim_indexes=dim_indexes, allowed_pairs=allowed_pairs)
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
