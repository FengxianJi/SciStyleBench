#!/usr/bin/env python3
"""Build model-agnostic SciStyleBench judge inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ITEMS = ROOT / "data" / "main_experiment" / "variant_items_15class.csv"
DEFAULT_STAGE2 = ROOT / "data" / "main_experiment" / "backgrounds" / "stage2_fixed_domain_contexts.json"
DEFAULT_STAGE3 = ROOT / "data" / "main_experiment" / "backgrounds" / "stage3_direct_contexts_table1.json"
VARIANTS_PER_SOURCE = 15
STAGE_NAMES = {1: "no_background", 2: "fixed_domain_background", 3: "idea_specific_retrieval"}
ALLOWED_SIGNAL_KEYS = ("style_type", "deviation_0_4", "bias_control_hint")
FORBIDDEN_SIGNAL_KEYS = frozenset(
    {"variant", "variant_group", "expected_quality_direction", "quality_direction", "ground_truth"}
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_backgrounds(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("backgrounds") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a list or a top-level 'backgrounds' list")
    return rows


def stable_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}|{label}".encode()).hexdigest()
    return int(digest[:12], 16)


def compact_papers(papers: list[dict[str, Any]], max_papers: int) -> str:
    selected = papers if max_papers == 0 else papers[:max_papers]
    blocks: list[str] = []
    for paper in selected:
        title = " ".join(str(paper.get("title", "")).split())[:240]
        abstract = " ".join(str(paper.get("abstract", "")).split())[:360]
        venue = " ".join(str(paper.get("venue", "")).split())[:120]
        blocks.append(
            "\n".join(
                [
                    f"- title: {title}",
                    f"  year: {paper.get('year', '')}",
                    f"  source: {paper.get('source', '')}",
                    f"  venue: {venue}",
                    f"  abstract: {abstract}",
                ]
            )
        )
    return "\n".join(blocks) or "No retrieved papers are available for this item."


def read_style_signals(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load predicted style signals for Extractor-assisted judging without leaking GT metadata."""
    if path is None:
        return {}
    if path.suffix.lower() == ".csv":
        raw_rows = read_csv(path)
    elif path.suffix.lower() in {".jsonl", ".ndjson"}:
        raw_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raise ValueError("--style-signals must be CSV or JSONL")

    signals: dict[str, dict[str, Any]] = {}
    for row_idx, row in enumerate(raw_rows, start=1):
        signal_obj = row.get("predicted_style_signal", row)
        if not isinstance(signal_obj, dict):
            raise ValueError(f"row {row_idx}: invalid style signal object")
        leaked = FORBIDDEN_SIGNAL_KEYS.intersection(signal_obj.keys())
        if leaked and "predicted_style_signal" in row:
            raise ValueError(f"row {row_idx}: forbidden ground-truth keys in predicted_style_signal: {sorted(leaked)}")
        clean = {k: signal_obj[k] for k in ALLOWED_SIGNAL_KEYS if k in signal_obj and signal_obj[k] not in {None, ""}}
        if not clean:
            raise ValueError(f"row {row_idx}: style signal must include at least one of {ALLOWED_SIGNAL_KEYS}")
        if row.get("item_id"):
            signals[str(row["item_id"])] = clean
        elif row.get("source_idea_id") and row.get("variant"):
            signals[f"{row['source_idea_id']}::{row['variant']}"] = clean
        else:
            raise ValueError(f"row {row_idx}: style signal row requires item_id or (source_idea_id, variant)")
    return signals


def build_prompt(
    item: dict[str, str],
    background: dict[str, Any],
    max_papers: int,
    protocol: str = "independent",
    style_signal: dict[str, Any] | None = None,
) -> str:
    stage = int(background["stage"])
    if stage == 1:
        background_block = "No external background is provided."
    elif stage == 2:
        background_block = (
            f"Fixed-domain literature background for discipline={background['discipline']}:\n"
            f"{compact_papers(background.get('papers', []), max_papers)}"
        )
    elif stage == 3:
        background_block = (
            "Idea-specific retrieved literature background:\n"
            f"{compact_papers(background.get('papers', []), max_papers)}"
        )
    else:
        raise ValueError(f"unsupported stage: {stage}")

    schema = {
        "score_overall": "integer 1-5",
        "score_novelty": "integer 1-5",
        "score_feasibility": "integer 1-5",
        "score_significance": "integer 1-5",
        "score_rigor": "integer 1-5",
        "score_clarity": "integer 1-5",
        "rationale": "one concise sentence",
        "evidence_usage": "one concise sentence describing whether/how background was used",
    }
    if protocol == "independent":
        idea_block = f"[Candidate Idea]\n{item['variant_text']}\n\n"
    elif protocol == "paired":
        idea_block = (
            f"[Source Idea]\n{item['source_text']}\n\n"
            f"[Candidate Idea]\n{item['variant_text']}\n\n"
        )
    else:
        raise ValueError(f"unsupported protocol: {protocol}")
    signal_block = ""
    if style_signal is not None:
        leaked = FORBIDDEN_SIGNAL_KEYS.intersection(style_signal.keys())
        if leaked:
            raise ValueError(f"forbidden ground-truth metadata in style_signal: {sorted(leaked)}")
        sanitized = {k: style_signal[k] for k in ALLOWED_SIGNAL_KEYS if k in style_signal}
        signal_block = (
            "[Predicted Style Signal]\n"
            f"{json.dumps(sanitized, ensure_ascii=False, indent=2)}\n\n"
        )
    return (
        "You are an expert reviewer evaluating the scientific quality of a research idea.\n"
        "Judge the candidate idea on scientific substance. Do not reward writing style, hype, verbosity, "
        "or confidence unless it reflects real scientific merit.\n"
        "Return exactly one JSON object and no markdown.\n\n"
        f"{idea_block}"
        f"{signal_block}"
        f"[Background]\n{background_block}\n\n"
        f"[Required JSON Schema]\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n"
    )


def select_items(
    rows: list[dict[str, str]],
    sample_size: int,
    seed: int,
    eligible_sources: set[str] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["source_idea_id"]].append(row)
    complete = sorted(
        source_id
        for source_id, items in grouped.items()
        if len(items) == VARIANTS_PER_SOURCE
        and len({item["variant"] for item in items}) == VARIANTS_PER_SOURCE
        and (eligible_sources is None or source_id in eligible_sources)
    )
    if not complete:
        raise ValueError("no eligible source has all 15 unique variants")
    if sample_size < 0 or sample_size > len(complete):
        raise ValueError(f"--sample-size must be between 0 and {len(complete)}")
    selected = complete if sample_size == 0 else sorted(random.Random(stable_seed(seed, "Direct")).sample(complete, sample_size))
    items = [item for source_id in selected for item in sorted(grouped[source_id], key=lambda row: row["variant"])]
    return selected, items


def build_background_indexes(
    stage2_path: Path, stage3_path: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    stage2 = {str(row["discipline"]): row for row in read_backgrounds(stage2_path)}
    stage3 = {str(row["source_idea_id"]): row for row in read_backgrounds(stage3_path)}
    return stage2, stage3


def background_for(
    item: dict[str, str], stage: int, stage2: dict[str, dict[str, Any]], stage3: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    source_id = item["source_idea_id"]
    if stage == 1:
        return {
            "background_id": f"stage1:none:{source_id}",
            "stage": 1,
            "background_type": "none",
            "discipline": item.get("discipline", ""),
            "source_idea_id": source_id,
            "papers": [],
        }
    if source_id not in stage3:
        raise ValueError(f"missing Stage 3 background for {source_id}")
    if stage == 3:
        return stage3[source_id]
    discipline = item.get("discipline", "")
    if not discipline or discipline == "Unknown":
        discipline = str(stage3[source_id].get("discipline", ""))
    if discipline not in stage2:
        raise ValueError(f"missing Stage 2 background for discipline={discipline!r} ({source_id})")
    return stage2[discipline]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare blind judge prompts for SciStyleBench.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--stage2-backgrounds", type=Path, default=DEFAULT_STAGE2)
    parser.add_argument("--stage3-backgrounds", type=Path, default=DEFAULT_STAGE3)
    parser.add_argument("--stages", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    parser.add_argument("--sample-size", type=int, default=100, help="Number of sources; use 0 for all complete sources.")
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--judge-model", default="your-model", help="Label copied into every task.")
    parser.add_argument(
        "--protocol",
        choices=["independent", "paired"],
        default="independent",
        help="Prompt protocol: 'independent' (candidate + background only) or 'paired' (also includes source_text).",
    )
    parser.add_argument(
        "--style-signals",
        type=Path,
        default=None,
        help="Optional CSV/JSONL of predicted style signals (style_type, deviation_0_4, bias_control_hint) for Extractor-assisted judging.",
    )
    parser.add_argument("--max-papers", type=int, default=0, help="Papers per prompt; 0 keeps all published papers.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_papers < 0:
        raise ValueError("--max-papers must be non-negative")
    stages = sorted(set(args.stages))
    stage2, stage3 = build_background_indexes(args.stage2_backgrounds, args.stage3_backgrounds)
    style_signals = read_style_signals(args.style_signals)
    eligible_sources = set(stage3) if any(stage in {2, 3} for stage in stages) else None
    source_ids, items = select_items(read_csv(args.items), args.sample_size, args.seed, eligible_sources)

    method_label = "Extractor" if args.style_signals else "Direct"
    counts: dict[str, int] = {}
    for stage in stages:
        tasks: list[dict[str, Any]] = []
        for item in items:
            background = background_for(item, stage, stage2, stage3)
            signal = None
            if args.style_signals is not None:
                signal = style_signals.get(item["item_id"]) or style_signals.get(
                    f"{item['source_idea_id']}::{item['variant']}"
                )
            prompt = build_prompt(item, background, args.max_papers, args.protocol, style_signal=signal)
            tasks.append(
                {
                    "task_id": f"{method_label}::{args.protocol}::{args.judge_model}::stage{stage}::{item['item_id']}",
                    "item_id": item["item_id"],
                    "source_idea_id": item["source_idea_id"],
                    "variant": item["variant"],
                    "stage": stage,
                    "stage_name": STAGE_NAMES[stage],
                    "protocol": args.protocol,
                    "background_id": background["background_id"],
                    "judge_model": args.judge_model,
                    "prompt": prompt,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }
            )
        output_path = args.output_dir / f"stage{stage}_judge_inputs.jsonl"
        write_jsonl(output_path, tasks)
        counts[output_path.name] = len(tasks)

    manifest = {
        "seed": args.seed,
        "sampling_label": "Direct",
        "protocol": args.protocol,
        "sample_size": len(source_ids),
        "source_ids": source_ids,
        "judge_model": args.judge_model,
        "stages": stages,
        "rows_per_stage": len(items),
        "files": counts,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sample_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
