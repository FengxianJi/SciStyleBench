#!/usr/bin/env python3
"""Plot Figure 4 strictly aligned with Table 1 (table1_recomputed_clustered_se.csv).

Fixes the legacy Table 1 vs Figure 4 discrepancies noted in the AAAI-27 reviews:
- No-background Llama-3.1-8B AWR: Direct = 0.010, Extractor = 0.990
- No-background OpenReviewer SRR: Direct = 0.160, Extractor = 0.370

Run `--verify-only` to validate alignment using only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "analysis" / "tables" / "table1_recomputed_clustered_se.csv"
DEFAULT_OUT_DIR = ROOT / "analysis" / "figures"

MODELS = [
    "Qwen3.5-4B",
    "Llama-3.1-8B",
    "Qwen3.5-27B",
    "DeepSeek",
    "OpenReviewer",
    "AI-Scientist-Llama3.1-8B",
]
SHORT_MODELS = {
    "Qwen3.5-4B": "Qwen-4B",
    "Llama-3.1-8B": "Llama-8B",
    "Qwen3.5-27B": "Qwen-27B",
    "DeepSeek": "DeepSeek",
    "OpenReviewer": "OpenRev",
    "AI-Scientist-Llama3.1-8B": "AI-Sci",
}
STAGE_ORDER = [1, 2, 3]
STAGE_TITLES = {
    1: "No Background",
    2: "Fixed-domain Background",
    3: "Idea-specific Retrieval",
}
STAGE_BG_COLORS = {1: "#EEF4FA", 2: "#EEF6F0", 3: "#FEF8EA"}
METRICS = [
    ("SBI", "SBI Score", "#0072B2", "lower", 2.45, [0.0, 1.0, 2.0]),
    ("SRR", "SRR", "#E69F00", "higher", 1.78, [0.0, 0.5, 1.0]),
    ("AWR", "AWR", "#D55E00", "higher", 1.84, [0.0, 0.5, 1.0]),
]


def load_table1_data(csv_path: Path) -> dict[tuple[str, str, int], dict[str, float]]:
    data: dict[tuple[str, str, int], dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["judge_method"] in ("Direct", "Trained Style Extractor"):
                data[(row["judge_method"], row["base_model"], int(row["stage"]))] = {
                    "SBI": float(row["SBI"]),
                    "SBI_se": float(row["SBI_clustered_se"]),
                    "SRR": float(row["SRR"]),
                    "SRR_se": float(row["SRR_clustered_se"]),
                    "AWR": float(row["AWR"]),
                    "AWR_se": float(row["AWR_clustered_se"]),
                }
    return data


def verify_key_cells(data: dict[tuple[str, str, int], dict[str, float]]) -> dict[str, float]:
    checks = {
        "no_bg_llama8b_awr_direct": data[("Direct", "Llama-3.1-8B", 1)]["AWR"],
        "no_bg_llama8b_awr_ext": data[("Trained Style Extractor", "Llama-3.1-8B", 1)]["AWR"],
        "no_bg_openrev_srr_direct": data[("Direct", "OpenReviewer", 1)]["SRR"],
        "no_bg_openrev_srr_ext": data[("Trained Style Extractor", "OpenReviewer", 1)]["SRR"],
        "fixed_bg_openrev_sbi_ext": data[("Trained Style Extractor", "OpenReviewer", 2)]["SBI"],
        "fixed_bg_openrev_srr_ext": data[("Trained Style Extractor", "OpenReviewer", 2)]["SRR"],
        "fixed_bg_openrev_awr_ext": data[("Trained Style Extractor", "OpenReviewer", 2)]["AWR"],
    }
    assert abs(checks["no_bg_llama8b_awr_direct"] - 0.010) < 1e-4, checks
    assert abs(checks["no_bg_llama8b_awr_ext"] - 0.990) < 1e-4, checks
    assert abs(checks["no_bg_openrev_srr_direct"] - 0.160) < 1e-4, checks
    assert abs(checks["no_bg_openrev_srr_ext"] - 0.370) < 1e-4, checks
    return checks


def render_figure(data: dict[tuple[str, str, int], dict[str, float]], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
    })

    fig, axes = plt.subplots(3, 1, figsize=(14.5, 3.4), sharex=True)
    fig.subplots_adjust(left=0.05, right=0.992, top=0.90, bottom=0.10, hspace=0.0)

    x_positions: list[float] = []
    x_labels: list[str] = []
    stage_spans: list[tuple[int, float, float, float]] = []
    cursor = 0.0
    for stage in STAGE_ORDER:
        start_x = cursor - 0.5
        stage_xs = []
        for m in MODELS:
            x_positions.append(cursor)
            stage_xs.append(cursor)
            x_labels.append(SHORT_MODELS[m])
            cursor += 1.0
        stage_spans.append((stage, start_x, (cursor - 1.0) + 0.5, 0.5 * (stage_xs[0] + stage_xs[-1])))

    x_arr = np.array(x_positions)
    bar_w = 0.36
    gray_color = "#A9B2BA"

    for row_idx, (metric, ylabel, accent_color, _direction, ylim_top, yticks) in enumerate(METRICS):
        ax = axes[row_idx]
        ax.set_xlim(stage_spans[0][1], stage_spans[-1][2])
        ax.set_ylim(0.0, ylim_top)
        ax.set_yticks(yticks)
        ax.tick_params(axis="y", labelsize=7.5, pad=2)
        if row_idx < 2:
            ax.tick_params(axis="x", length=0)
        ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold", color="#222222", labelpad=4)

        for idx, (stage, x0, x1, xc) in enumerate(stage_spans):
            ax.axvspan(x0, x1, color=STAGE_BG_COLORS[stage], zorder=0)
            if idx > 0:
                ax.axvline(x0, color="#B8C2CC", linestyle="--", linewidth=0.8, zorder=1)
            if row_idx == 0:
                ax.text(xc, ylim_top * 1.04, STAGE_TITLES[stage], ha="center", va="bottom", fontsize=9.0, fontweight="bold")

        direct_vals, direct_ses, ext_vals, ext_ses = [], [], [], []
        for stage in STAGE_ORDER:
            for m in MODELS:
                d = data[("Direct", m, stage)]
                e = data[("Trained Style Extractor", m, stage)]
                direct_vals.append(d[metric])
                direct_ses.append(d[f"{metric}_se"])
                ext_vals.append(e[metric])
                ext_ses.append(e[f"{metric}_se"])

        ax.bar(x_arr - bar_w / 2, direct_vals, width=bar_w, yerr=direct_ses, capsize=1.5, color=gray_color, label="Direct", zorder=3)
        ax.bar(x_arr + bar_w / 2, ext_vals, width=bar_w, yerr=ext_ses, capsize=1.5, color=accent_color, label="Extractor", zorder=3)
        ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=1)

    axes[-1].set_xticks(x_arr)
    axes[-1].set_xticklabels(x_labels, fontsize=7.5)
    axes[0].legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "figure4_aligned.pdf"
    png_path = out_dir / "figure4_aligned.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [str(pdf_path), str(png_path)]


def rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and plot Figure 4 aligned with Table 1.")
    parser.add_argument("--table1-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--verify-only", action="store_true", help="Verify Table 1 alignment without matplotlib.")
    args = parser.parse_args()

    data = load_table1_data(args.table1_csv)
    checks = verify_key_cells(data)
    if not args.verify_only:
        outputs = [rel_posix(Path(p)) for p in render_figure(data, args.out_dir)]
    else:
        outputs = [
            rel_posix(p)
            for p in (args.out_dir / "figure4_aligned.pdf", args.out_dir / "figure4_aligned.png")
            if p.exists()
        ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    verification = {
        "source_csv": rel_posix(args.table1_csv),
        "key_checks": checks,
        "outputs": outputs,
    }
    (args.out_dir / "fig4_data_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
