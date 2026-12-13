"""Aggregates run_log.jsonl into summary_table.md and comparison_chart.png."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import AstraBaselineModel


def _fmt(val: float | None, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}{suffix}"


def aggregate_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_model[r["model_name"]].append(r)

    rows: list[dict[str, Any]] = []
    for model_name, recs in by_model.items():
        is_dry = any(r.get("is_dry_run") for r in recs)

        track_a = [r for r in recs if r["track"] == "track_a_videomme"]
        track_b = [r for r in recs if r["track"] == "track_b_mvbench"]
        track_c = [r for r in recs if r["track"] == "track_c_needle"]

        # Track A accuracy
        acc_a = (100.0 * sum(1 for r in track_a if r.get("is_correct")) / len(track_a)) if track_a else None

        # Track B temporal delta (highest num_frames vs lowest num_frames)
        frames_present = sorted({int(r["num_frames"]) for r in track_b})
        acc_b_multi = None
        temporal_delta = None
        if frames_present:
            lo, hi = frames_present[0], frames_present[-1]
            b_lo = [r for r in track_b if int(r["num_frames"]) == lo]
            b_hi = [r for r in track_b if int(r["num_frames"]) == hi]
            acc_lo = (100.0 * sum(1 for r in b_lo if r.get("is_correct")) / len(b_lo)) if b_lo else None
            acc_hi = (100.0 * sum(1 for r in b_hi if r.get("is_correct")) / len(b_hi)) if b_hi else None
            acc_b_multi = acc_hi
            if lo != hi and acc_lo is not None and acc_hi is not None:
                temporal_delta = acc_hi - acc_lo

        # Overall MCQ accuracy (Track A + Track B multi-frame)
        mcq_eval = track_a + ([r for r in track_b if int(r["num_frames"]) == frames_present[-1]] if frames_present else [])
        overall_acc = (100.0 * sum(1 for r in mcq_eval if r.get("is_correct")) / len(mcq_eval)) if mcq_eval else None

        # Track C Needle MAE & Recall@2s
        c_errors = [r["abs_error_sec"] for r in track_c if r.get("abs_error_sec") is not None]
        mae_c = (sum(c_errors) / len(c_errors)) if c_errors else None
        recall_2s = (100.0 * sum(1 for r in track_c if r.get("within_2s")) / len(track_c)) if track_c else None

        # Latency per video-minute & Peak VRAM (GB)
        tot_lat = sum(float(r.get("latency_sec", 0.0)) for r in recs)
        tot_vid_min = sum(max(float(r.get("video_duration_sec", 0.0)), 1.0) for r in recs) / 60.0
        lat_per_min = (tot_lat / tot_vid_min) if tot_vid_min > 0 else None
        peak_vram_gb = max((float(r.get("peak_vram_mb", 0.0)) / 1024.0 for r in recs), default=0.0)
        eff_acc_per_gb = (overall_acc / peak_vram_gb) if (overall_acc is not None and peak_vram_gb > 0.05) else None
        parse_errors = sum(1 for r in recs if r.get("parse_error"))

        rows.append({
            "model_name": f"{model_name} [DRY-RUN]" if is_dry else model_name,
            "accuracy_pct": overall_acc,
            "track_a_acc_pct": acc_a,
            "track_b_multi_acc_pct": acc_b_multi,
            "temporal_delta_pct": temporal_delta,
            "needle_mae_sec": mae_c,
            "needle_recall_2s_pct": recall_2s,
            "latency_sec_per_vid_min": lat_per_min,
            "peak_vram_gb": peak_vram_gb if peak_vram_gb > 0 else None,
            "efficiency_acc_per_gb": eff_acc_per_gb,
            "parse_errors": parse_errors,
            "total_evals": len(recs),
        })
    return rows


def generate_report(
    log_path: Path,
    output_dir: Path,
    include_astra_reference: bool = True,
) -> tuple[Path, Path]:
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary_rows = aggregate_metrics(records)

    if include_astra_reference and not any("gpt-6.3-astra" in r["model_name"].lower() for r in summary_rows):
        ref = AstraBaselineModel.get_reference_summary()
        summary_rows.append({
            "model_name": ref["model"],
            "accuracy_pct": ref["tracks"]["videomme_short_acc_pct"],
            "track_a_acc_pct": ref["tracks"]["videomme_short_acc_pct"],
            "track_b_multi_acc_pct": ref["tracks"]["mvbench_acc_pct"],
            "temporal_delta_pct": ref["tracks"]["mvbench_temporal_delta_pct"],
            "needle_mae_sec": ref["tracks"]["needle_mae_sec"],
            "needle_recall_2s_pct": None,
            "latency_sec_per_vid_min": None,
            "peak_vram_gb": None,
            "efficiency_acc_per_gb": None,
            "parse_errors": 0,
            "total_evals": 0,
            "note": f"Published LVBench={ref['lvbench_accuracy_pct']}% (${ref['lvbench_cost_usd_per_answer']}/ans)",
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "summary_table.md"
    chart_path = output_dir / "comparison_chart.png"

    lines = [
        "# Video Model Benchmark Summary",
        "",
        "| Model | Accuracy (%) | Video-MME Short (%) | MVBench Multi-Frame (%) | Temporal Delta (%) | Timestamp MAE (±s) | Recall@±2s (%) | Latency (sec / vid-min) | Peak VRAM (GB) | Efficiency (Acc/GB) | Parse Errors |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['model_name']} | {_fmt(r['accuracy_pct'], '%')} | {_fmt(r['track_a_acc_pct'], '%')} | "
            f"{_fmt(r['track_b_multi_acc_pct'], '%')} | {_fmt(r['temporal_delta_pct'], '%')} | "
            f"{_fmt(r['needle_mae_sec'], 's', 2)} | {_fmt(r['needle_recall_2s_pct'], '%')} | "
            f"{_fmt(r['latency_sec_per_vid_min'], 's', 2)} | {_fmt(r['peak_vram_gb'], ' GB', 2)} | "
            f"{_fmt(r['efficiency_acc_per_gb'], '', 2)} | {r['parse_errors']} |"
        )
    lines.extend([
        "",
        "> **Reference note:** Published Astra 6.3 LVBench baseline is `90.6%` at `$0.26`/answer; tracks without an official published score show `N/A` unless run live with `--baseline-mode api`.",
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Grouped bar chart: Accuracy (%) vs Efficiency (Acc / GB VRAM)
    labels = [r["model_name"] for r in summary_rows]
    acc_vals = [float(r["accuracy_pct"] or 0.0) for r in summary_rows]
    eff_vals = [float(r["efficiency_acc_per_gb"] or 0.0) for r in summary_rows]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    b1 = ax1.bar(x - width / 2, acc_vals, width, label="MCQ Accuracy (%)", color="#3b82f6")
    ax1.set_ylabel("Accuracy (%)", color="#1d4ed8")
    ax1.set_ylim(0, 105)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=10, ha="right")

    ax2 = ax1.twinx()
    b2 = ax2.bar(x + width / 2, eff_vals, width, label="Efficiency (Acc / GB VRAM)", color="#10b981")
    ax2.set_ylabel("Efficiency (Acc / GB VRAM)", color="#047857")
    max_eff = max(eff_vals) if any(eff_vals) else 10.0
    ax2.set_ylim(0, max(10.0, max_eff * 1.25))

    for rect, raw_val in zip(b1, [r["accuracy_pct"] for r in summary_rows]):
        txt = f"{raw_val:.1f}%" if raw_val is not None else "N/A"
        ax1.annotate(txt, (rect.get_x() + rect.get_width() / 2, rect.get_height()), ha="center", va="bottom", fontsize=9)
    for rect, raw_val in zip(b2, [r["efficiency_acc_per_gb"] for r in summary_rows]):
        txt = f"{raw_val:.1f}" if raw_val is not None else "N/A"
        ax2.annotate(txt, (rect.get_x() + rect.get_width() / 2, rect.get_height()), ha="center", va="bottom", fontsize=9)

    ax1.set_title("Video Model Benchmark: Accuracy vs. VRAM Efficiency")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    return md_path, chart_path


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate benchmark run_log.jsonl into summary_table.md and comparison_chart.png")
    p.add_argument("--log", default="./results/run_log.jsonl")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--no-astra-reference", action="store_true")
    args = p.parse_args()
    log_path = Path(args.log)
    out_dir = Path(args.output_dir) if args.output_dir else log_path.parent
    md_path, chart_path = generate_report(log_path, out_dir, include_astra_reference=not args.no_astra_reference)
    print(f"Wrote {md_path} and {chart_path}")


if __name__ == "__main__":
    main()
