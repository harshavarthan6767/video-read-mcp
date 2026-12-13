"""Colab-Friendly Video Model Benchmark Suite (Local Model vs. Astra 6.3).

Usage examples:
  python benchmark.py --dry-run --tracks all --limit 6 --frames 1,16
  python benchmark.py --tracks all --limit 30 --frames 1,16 --model qwen-omni --baseline-mode reference
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from dataset_utils import load_mvbench, load_needle_manifest, load_videomme_short
from models import (
    AstraBaselineModel,
    BaseVideoModel,
    DummyMockModel,
    LocalColabModel,
    RemoteOmniBenchModel,
    get_video_duration_sec,
    judge_open_ended,
)
from report import generate_report

MCQ_PROMPT_TEMPLATE = (
    "Watch the video carefully and answer the multiple-choice question.\n"
    "Question: {question}\n"
    "Options:\n{options}\n\n"
    "Reply with ONLY a single uppercase letter (A, B, C, or D)."
)

NEEDLE_PROMPT_TEMPLATE = (
    "Watch the video carefully to locate the requested event.\n"
    "Question: {question}\n\n"
    "Reply with ONLY the timestamp in seconds as a single number (for example: 4.5)."
)


def extract_mcq_choice(raw_output: str) -> str:
    """Strictly extract a single A/B/C/D answer, or return PARSE_ERROR."""
    text = (raw_output or "").strip()
    patterns = [
        r"^\s*([A-D])\s*[\.\):]?\s*$",
        r"(?:answer|choice|option)\s*[:\-]?\s*\(?([A-D])\)?\b",
        r"^\s*\(?([A-D])\)?[\.\):]\s*",
        r"\b([A-D])\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).upper()
    return "PARSE_ERROR"


def extract_timestamp_sec(raw_output: str) -> float | str:
    """Strictly extract a numeric timestamp in seconds (supports mm:ss or float), or PARSE_ERROR."""
    text = (raw_output or "").strip()
    mmss = re.search(r"\b(\d{1,2}):(\d{2}(?:\.\d+)?)\b", text)
    if mmss:
        return round(int(mmss.group(1)) * 60.0 + float(mmss.group(2)), 3)
    num = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?\b", text, flags=re.IGNORECASE)
    if num:
        val = float(num.group(1))
        if val >= 0.0:
            return round(val, 3)
    return "PARSE_ERROR"


def load_completed_keys(log_path: Path) -> set[tuple[str, str, int, str]]:
    """Read existing JSONL checkpoint so restarts skip already-finished clips."""
    done: set[tuple[str, str, int, str]] = set()
    if not log_path.exists():
        return done
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            done.add((rec["track"], rec["video_id"], int(rec["num_frames"]), rec["model_name"]))
        except Exception:
            continue
    return done


def append_jsonl(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()


def evaluate_item(
    model: BaseVideoModel,
    item: dict[str, Any],
    num_frames: int,
    use_judge: bool = False,
) -> dict[str, Any]:
    task_kind = item["task_kind"]
    if task_kind == "mcq":
        prompt = MCQ_PROMPT_TEMPLATE.format(question=item["question"], options=item["options_text"])
    else:
        prompt = NEEDLE_PROMPT_TEMPLATE.format(question=item["question"])

    duration_sec = get_video_duration_sec(item["video_path"])
    out = model.predict(item["video_path"], prompt, num_frames=num_frames, task_kind=task_kind)
    raw = out.get("raw_output", "")

    if task_kind == "mcq":
        parsed: Any = extract_mcq_choice(raw)
        is_correct = parsed != "PARSE_ERROR" and parsed == item["answer"]
        abs_error_sec = None
        within_2s = None
    else:
        parsed = extract_timestamp_sec(raw)
        is_correct = None
        if parsed == "PARSE_ERROR":
            abs_error_sec = None
            within_2s = False
        else:
            ts = float(parsed)
            start_s = float(item["start_sec"])
            end_s = float(item["end_sec"])
            # Error is 0 if inside [start_sec, end_sec], else distance to nearest boundary
            if start_s <= ts <= end_s:
                abs_error_sec = 0.0
            else:
                abs_error_sec = round(min(abs(ts - start_s), abs(ts - end_s)), 3)
            within_2s = abs_error_sec <= 2.0

    rec: dict[str, Any] = {
        "track": item["track"],
        "subtask": item["subtask"],
        "task_kind": task_kind,
        "video_id": item["video_id"],
        "num_frames": int(num_frames),
        "model_name": model.name,
        "is_dry_run": bool(model.is_dry_run),
        "audio_enabled": bool(out.get("audio_enabled", model.supports_audio)),
        "ground_truth": item["answer"],
        "parsed_answer": parsed,
        "parse_error": parsed == "PARSE_ERROR",
        "is_correct": is_correct,
        "abs_error_sec": abs_error_sec,
        "within_2s": within_2s,
        "raw_output": raw,
        "latency_sec": float(out.get("latency_sec", 0.0)),
        "video_duration_sec": round(duration_sec, 3),
        "peak_vram_mb": float(out.get("peak_vram_mb", 0.0)),
    }
    if use_judge:
        rec["judge"] = judge_open_ended(item["question"], str(item["answer"]), raw)
    return rec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab Video Model Benchmark Suite (Local Model vs. Astra 6.3)")
    p.add_argument("--tracks", default="all", help="Comma-separated tracks or 'all': a,b,c (videomme,mvbench,needle)")
    p.add_argument("--limit", type=int, default=30, help="Number of clips for Track A and Track B (default: 30)")
    p.add_argument("--frames", default="1,16", help="Comma-separated frame counts for Track B ablation (default: 1,16)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    p.add_argument("--model", choices=["mock", "qwen-omni", "remote", "custom"], default="qwen-omni")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-Omni-3B")
    p.add_argument("--backend-url", default="", help="Live Colab/vLLM-Omni server URL when --model remote")
    p.add_argument("--backend-api-key", default="", help="Optional Bearer token for --backend-url")
    p.add_argument("--no-audio", action="store_true", help="Disable audio input on LocalColabModel")
    p.add_argument("--baseline-mode", choices=["none", "reference", "api"], default="reference")
    p.add_argument("--cache-dir", default="./bench_cache")
    p.add_argument("--results-dir", default=None, help="Output dir (defaults to ./results or ./results_dry_run)")
    p.add_argument("--manifest", default="./needle_manifest.json")
    p.add_argument("--judge", action="store_true", help="Enable optional LLM-as-a-Judge hook")
    p.add_argument("--dry-run", action="store_true", help="Verify full pipeline end-to-end with DummyMockModel")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    results_dir = Path(args.results_dir) if args.results_dir else Path("./results_dry_run" if args.dry_run else "./results")
    log_path = results_dir / "run_log.jsonl"

    raw_tracks = [t.strip().lower() for t in args.tracks.split(",") if t.strip()]
    run_all = "all" in raw_tracks
    run_a = run_all or any(t in ("a", "track_a", "videomme") for t in raw_tracks)
    run_b = run_all or any(t in ("b", "track_b", "mvbench") for t in raw_tracks)
    run_c = run_all or any(t in ("c", "track_c", "needle") for t in raw_tracks)

    frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()] or [1, 16]
    multi_frame_n = max(frame_list)

    models_to_run: list[BaseVideoModel] = []
    if args.dry_run or args.model == "mock":
        models_to_run.append(DummyMockModel())
    elif args.model == "remote" or args.backend_url:
        if not args.backend_url:
            raise ValueError("--backend-url is required when --model remote")
        models_to_run.append(
            RemoteOmniBenchModel(
                endpoint_url=args.backend_url,
                api_key=args.backend_api_key,
                use_audio=not args.no_audio,
            )
        )
    else:
        models_to_run.append(LocalColabModel(model_id=args.model_id, use_audio=not args.no_audio))

    if args.baseline_mode == "api" and not args.dry_run:
        models_to_run.append(AstraBaselineModel(mode="api"))

    items: list[dict[str, Any]] = []
    if run_a:
        print(f"[Track A] Loading Video-MME Short (limit={args.limit}, seed={args.seed}, dry_run={args.dry_run})...")
        items.extend(load_videomme_short(limit=args.limit, seed=args.seed, cache_dir=cache_dir, dry_run=args.dry_run))
    if run_b:
        print(f"[Track B] Loading MVBench temporal tasks (limit={args.limit}, seed={args.seed}, dry_run={args.dry_run})...")
        items.extend(load_mvbench(limit=args.limit, seed=args.seed, cache_dir=cache_dir, dry_run=args.dry_run))
    if run_c:
        print(f"[Track C] Loading Needle-in-a-Video manifest from {args.manifest}...")
        items.extend(load_needle_manifest(Path(args.manifest), generate_samples=True))

    completed = load_completed_keys(log_path)
    print(f"Loaded {len(items)} total items | Resuming with {len(completed)} cached results in {log_path}")

    for m in models_to_run:
        for item in items:
            # Track B runs every ablation frame setting; Track A and C run at max frame setting
            nf_runs = frame_list if item["track"] == "track_b_mvbench" else [multi_frame_n]
            if isinstance(m, AstraBaselineModel):
                nf_runs = [multi_frame_n]
            for nf in nf_runs:
                key = (item["track"], item["video_id"], int(nf), m.name)
                if key in completed:
                    continue
                rec = evaluate_item(m, item, num_frames=nf, use_judge=args.judge)
                append_jsonl(log_path, rec)
                completed.add(key)

    include_ref = args.baseline_mode == "reference"
    generate_report(log_path=log_path, output_dir=results_dir, include_astra_reference=include_ref)
    print(f"Done! Results written to {results_dir}")


if __name__ == "__main__":
    main()
