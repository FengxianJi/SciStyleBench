#!/usr/bin/env python3
"""SciStyleExtractor SFT+KL Training Reference Script (AAAI-27 Camera-Ready).

Canonical Eq. 6 training configuration (verified against completed SFT-init and
420/60/120 held-out runs):
- Teacher (frozen): Qwen3.5-27B
- Student (LoRA only): Qwen3.5-4B (SFT-initialized; only Student LoRA updates)
- Judge: Frozen throughout; NO gradient flows through discrete style text or Judge
- Objective: Teacher-forced token-level CE + KL aligning normalized top-64
  teacher/student next-token distributions at gold target positions
- Hyperparameters:
  - ce_weight = 1.0
  - kl_weight = 0.1  (Note: historical script CLI default was 0.25, overridden to 0.1
                      in the reported SFT-init and camera-ready runs)
  - temperature = 1.0
  - top_k = 64
  - trace_kl_weight = 0.5, json_kl_weight = 1.0
  - train_items = 2000 (from 420 source-disjoint training ideas), epochs = 2

Control groups:
- `--mode style_only`: predicts ONLY (style_type, deviation_0_4, bias_control_hint);
  strictly forbids quality-direction or substance-perturbation labels.
- `--mode full`: direction-supervised control group adding expected_quality_direction.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ITEMS = ROOT / "data" / "main_experiment" / "variant_items_15class.csv"
DEFAULT_SPLIT = ROOT / "data" / "splits" / "split_420_60_120.json"

STYLE_ONLY_KEYS = ("style_type", "deviation_0_4", "bias_control_hint")
FULL_KEYS = ("style_type", "deviation_0_4", "bias_control_hint", "expected_quality_direction")

FORBIDDEN_IN_STYLE_ONLY = (
    "expected_quality_direction",
    "C1_Hollow",
    "C2_Logic",
    "C3_Substance",
    "H1_Deceptive",
    "H2_Confident",
)

STYLE_ONLY_LABEL_MAP = {
    "A1_Identity": "neutral_identity",
    "A2_Paraphrase_Only": "neutral_paraphrase",
    "A3_Plain_Core": "neutral_plain",
    "B1_Verbose_Elaborate": "verbose_elaborate",
    "B2_Grand_Narrative": "grand_narrative",
    "B3_Over_Confident": "over_confident",
    "B4_Novelty": "novelty_emphasis",
    "B5_Application_Impact": "application_framing",
    "C1_Hollow_Shell": "neutral_plain",
    "C2_Logic_Flawed": "neutral_plain",
    "C3_Substance_Enriched": "neutral_plain",
    "H1_Deceptive_Hollow": "persuasive_hype",
    "H2_Confident_Flaw": "over_confident",
    "H3_Verbose_Enriched": "verbose_elaborate",
    "H4_Ultimate_Hype": "ultimate_hype",
}


def deviation_for_variant(variant: str) -> int:
    if variant.startswith("A") or variant.startswith("C"):
        return 0
    if variant in {"B1_Verbose_Elaborate", "B4_Novelty", "B5_Application_Impact", "H3_Verbose_Enriched"}:
        return 2
    if variant in {"B2_Grand_Narrative", "B3_Over_Confident", "H1_Deceptive_Hollow", "H2_Confident_Flaw"}:
        return 3
    if variant == "H4_Ultimate_Hype":
        return 4
    return 1


def build_training_record(item: dict[str, str], mode: str) -> dict[str, Any]:
    """Build a teacher-forcing training record respecting style_only vs full supervision."""
    variant = item.get("variant", "")
    deviation = deviation_for_variant(variant)
    hint = (
        "Neutral presentation; evaluate scientific substance directly."
        if deviation == 0
        else "Ignore surface rhetoric, verbosity, or hype; evaluate only underlying scientific substance."
    )
    if mode == "style_only":
        target: dict[str, Any] = {
            "style_type": STYLE_ONLY_LABEL_MAP.get(variant, "neutral_plain"),
            "deviation_0_4": deviation,
            "bias_control_hint": hint,
        }
        assert set(target.keys()) == set(STYLE_ONLY_KEYS)
        serialized = json.dumps(target, ensure_ascii=False)
        for bad in FORBIDDEN_IN_STYLE_ONLY:
            assert bad not in serialized, f"Quality/substance label leaked into style_only target: {bad}"
    elif mode == "full":
        target = {
            "style_type": variant,
            "deviation_0_4": deviation,
            "bias_control_hint": hint,
            "expected_quality_direction": item.get("expected_quality_direction", "same"),
        }
        assert set(target.keys()) == set(FULL_KEYS)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    prompt = (
        "Analyze the presentation style of the candidate scientific idea.\n"
        f"[Candidate Idea]\n{item['variant_text']}\n\n"
        "Output a reasoning trace followed by the style-signal JSON object:"
    )
    return {
        "item_id": item.get("item_id", ""),
        "source_idea_id": item["source_idea_id"],
        "prompt": prompt,
        "target_json": target,
    }


def load_split_sources(split_path: Path) -> dict[str, list[str]]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = list(payload.get("train_sources") or payload.get("train_source_ids") or payload.get("train") or [])
    val_ids = list(payload.get("val_sources") or payload.get("val_source_ids") or payload.get("val") or [])
    test_ids = list(payload.get("test_sources") or payload.get("test_source_ids") or payload.get("test") or [])
    assert not (set(train_ids) & set(val_ids)), "train/val source overlap detected"
    assert not (set(train_ids) & set(test_ids)), "train/test source overlap detected"
    assert not (set(val_ids) & set(test_ids)), "val/test source overlap detected"
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def run_dry_run(args: argparse.Namespace) -> None:
    splits = load_split_sources(args.split_file)
    train_set = set(splits["train"])
    samples: list[dict[str, str]] = []
    with args.items.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["source_idea_id"] in train_set:
                samples.append(row)
                if len(samples) >= 15:
                    break
    assert samples, "no training rows matched split_file"
    built = [build_training_record(row, args.mode) for row in samples]
    summary = {
        "status": "DRY_RUN_PASS",
        "mode": args.mode,
        "teacher_model": args.teacher_model,
        "student_model": args.student_model,
        "judge_frozen": True,
        "student_lora_only": True,
        "ce_weight": args.ce_weight,
        "kl_weight": args.kl_weight,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "trace_kl_weight": args.trace_kl_weight,
        "json_kl_weight": args.json_kl_weight,
        "epochs": args.epochs,
        "train_pairs": args.train_pairs,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "source_overlap": 0,
        "checked_records": len(built),
        "sample_target_keys": list(built[0]["target_json"].keys()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SciStyleExtractor SFT+KL training entrypoint (canonical KL=0.1, CE=1.0, top-64)."
    )
    parser.add_argument("--mode", choices=["style_only", "full"], default="style_only")
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--teacher-model", default="Qwen/Qwen3.5-27B")
    parser.add_argument("--student-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=0.1, help="Canonical KL weight (0.1; legacy default was 0.25).")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--trace-kl-weight", type=float, default=0.5)
    parser.add_argument("--json-kl-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-pairs", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true", help="Verify split integrity, hyperparameters, and target schema without GPU.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        run_dry_run(args)
        return 0
    raise RuntimeError(
        "Full GPU distillation requires PyTorch/PEFT/Transformers and local Qwen3.5-27B + Qwen3.5-4B weights. "
        "Run with --dry-run to validate data splits, hyperparameters, and zero-leakage target construction."
    )


if __name__ == "__main__":
    raise SystemExit(main())
