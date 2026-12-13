"""Unit tests for colab-video-bench regex parsers, remote model wrapper, and report aggregation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1] / "packages" / "colab-video-bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from benchmark import extract_mcq_choice, extract_timestamp_sec  # noqa: E402
from report import aggregate_metrics, generate_report  # noqa: E402


def test_extract_mcq_choice() -> None:
    assert extract_mcq_choice("A") == "A"
    assert extract_mcq_choice("Answer: C.") == "C"
    assert extract_mcq_choice("(b) Option text") == "B"
    assert extract_mcq_choice("Uncertain response without letter") == "PARSE_ERROR"


def test_extract_timestamp_sec() -> None:
    assert extract_timestamp_sec("4.5 seconds") == 4.5
    assert extract_timestamp_sec("01:05.5") == 65.5
    assert extract_timestamp_sec("No number here") == "PARSE_ERROR"


def test_report_aggregation(tmp_path: Path) -> None:
    records = [
        {
            "track": "track_a_videomme",
            "subtask": "Knowledge",
            "task_kind": "mcq",
            "video_id": "v1",
            "num_frames": 16,
            "model_name": "test-model",
            "is_dry_run": False,
            "is_correct": True,
            "parse_error": False,
            "latency_sec": 3.0,
            "video_duration_sec": 60.0,
            "peak_vram_mb": 4096.0,
        },
        {
            "track": "track_b_mvbench",
            "subtask": "action_prediction",
            "task_kind": "mcq",
            "video_id": "v2",
            "num_frames": 1,
            "model_name": "test-model",
            "is_dry_run": False,
            "is_correct": False,
            "parse_error": False,
            "latency_sec": 2.0,
            "video_duration_sec": 10.0,
            "peak_vram_mb": 3072.0,
        },
        {
            "track": "track_b_mvbench",
            "subtask": "action_prediction",
            "task_kind": "mcq",
            "video_id": "v2",
            "num_frames": 16,
            "model_name": "test-model",
            "is_dry_run": False,
            "is_correct": True,
            "parse_error": False,
            "latency_sec": 3.0,
            "video_duration_sec": 10.0,
            "peak_vram_mb": 4096.0,
        },
        {
            "track": "track_c_needle",
            "subtask": "needle_localization",
            "task_kind": "timestamp",
            "video_id": "n1",
            "num_frames": 16,
            "model_name": "test-model",
            "is_dry_run": False,
            "is_correct": None,
            "abs_error_sec": 1.0,
            "within_2s": True,
            "parse_error": False,
            "latency_sec": 2.0,
            "video_duration_sec": 15.0,
            "peak_vram_mb": 4096.0,
        },
    ]
    rows = aggregate_metrics(records)
    assert len(rows) == 1
    r = rows[0]
    assert r["accuracy_pct"] == 100.0
    assert r["temporal_delta_pct"] == 100.0
    assert r["needle_mae_sec"] == 1.0
    assert r["peak_vram_gb"] == 4.0

    log_path = tmp_path / "run_log.jsonl"
    log_path.write_text("\n".join(json.dumps(x) for x in records), encoding="utf-8")
    md_path, chart_path = generate_report(log_path, tmp_path)
    assert md_path.exists() and chart_path.exists()
