"""Zero-GPU CPU Event Radar for locating candidate zoom windows before video_read()."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def get_video_info(video_path: str) -> dict[str, Any]:
    """Inspect local video metadata without writing screenshots to disk."""
    path = Path(video_path).expanduser()
    if not path.is_file():
        return {"ok": False, "error": f"File not found: {path}"}

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"ok": False, "error": f"Could not open video: {path}"}
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    duration = (frames / fps) if fps > 0 else 0.0
    size_mb = path.stat().st_size / (1024 * 1024)
    return {
        "ok": True,
        "path": str(path),
        "duration_sec": round(duration, 3),
        "fps": round(fps, 3),
        "frame_count": frames,
        "width": width,
        "height": height,
        "size_mb": round(size_mb, 2),
    }


def _compute_audio_spikes(video_path: Path, bin_sec: float = 0.25) -> tuple[bool, list[tuple[float, float]]]:
    """Extract 16 kHz mono PCM via ffmpeg (if installed) and compute RMS z-scores per bin."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, []

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True, timeout=30)
    except Exception:
        return False, []

    if len(proc.stdout) < 44:
        return False, []

    import io

    try:
        with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
    except Exception:
        return False, []

    if pcm.size == 0 or sr <= 0:
        return False, []

    step = max(1, int(round(sr * bin_sec)))
    n_bins = pcm.size // step
    if n_bins == 0:
        return False, []

    trimmed = pcm[: n_bins * step].reshape(n_bins, step)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-8)
    mean = float(np.mean(rms))
    std = float(np.std(rms)) + 1e-6
    z = (rms - mean) / std
    return True, [(round((i + 0.5) * bin_sec, 3), float(z[i])) for i in range(n_bins)]


def _merge_nms_events(
    candidates: list[dict[str, Any]],
    duration: float,
    top_k: int,
    window_pad_sec: float,
    min_gap_sec: float = 1.5,
    min_z_score: float = 0.75,
) -> list[dict[str, Any]]:
    """Select top-K non-overlapping windows around peak scores, ranked highest-score first."""
    ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
    filtered = [c for c in ranked if c["score"] >= min_z_score] or ranked[:1]
    selected: list[dict[str, Any]] = []
    for cand in filtered:
        if any(abs(cand["peak_sec"] - s["peak_sec"]) < min_gap_sec for s in selected):
            continue
        start_s = max(0.0, round(cand["peak_sec"] - window_pad_sec, 2))
        end_s = min(round(duration, 2), round(cand["peak_sec"] + window_pad_sec, 2))
        if end_s - start_s < 0.8:
            end_s = min(round(duration, 2), round(start_s + 0.8, 2))
        selected.append({
            "start_sec": start_s,
            "end_sec": end_s,
            "peak_sec": round(cand["peak_sec"], 2),
            "score": round(cand["score"], 3),
            "kind": cand["kind"],
        })
        if len(selected) >= top_k:
            break
    return selected


def index_video_events(
    video_path: str,
    top_k: int = 5,
    sample_fps: float = 4.0,
    window_pad_sec: float = 1.0,
) -> dict[str, Any]:
    """Scan a video on CPU to detect motion spikes, scene cuts, and audio energy peaks."""
    info = get_video_info(video_path)
    if not info.get("ok"):
        return info

    path = Path(info["path"])
    duration = float(info["duration_sec"])
    native_fps = float(info["fps"]) or 25.0
    total_frames = int(info["frame_count"])
    if total_frames <= 1 or duration <= 0.0:
        return {**info, "audio_indexed": False, "events": []}

    step = max(1, int(round(native_fps / max(sample_fps, 0.5))))
    cap = cv2.VideoCapture(str(path))
    prev_bgr: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    samples: list[tuple[float, float, float]] = []

    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % step == 0:
                t_sec = idx / native_fps
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                bgr_f = small.astype(np.float32) / 255.0
                hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                cv2.normalize(hist, hist)

                if prev_bgr is not None and prev_hist is not None:
                    diff_score = float(np.mean(np.abs(bgr_f - prev_bgr)))
                    hist_corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    scene_delta = max(0.0, 1.0 - hist_corr)
                    samples.append((t_sec, diff_score, scene_delta))

                prev_bgr = bgr_f
                prev_hist = hist
            idx += 1
    finally:
        cap.release()

    candidates: list[dict[str, Any]] = []
    if samples:
        diffs = np.array([s[1] for s in samples], dtype=np.float32)
        scenes = np.array([s[2] for s in samples], dtype=np.float32)
        d_mean, d_std = float(np.mean(diffs)), float(np.std(diffs)) + 1e-6
        s_mean, s_std = float(np.mean(scenes)), float(np.std(scenes)) + 1e-6

        for t_sec, d_val, s_val in samples:
            z_diff = (d_val - d_mean) / d_std
            z_scene = (s_val - s_mean) / s_std
            if z_scene >= z_diff and s_val > 0.12:
                candidates.append({"peak_sec": t_sec, "score": z_scene, "kind": "scene_cut"})
            else:
                candidates.append({"peak_sec": t_sec, "score": z_diff, "kind": "visual_spike"})

    audio_indexed, audio_bins = _compute_audio_spikes(path)
    if audio_indexed:
        for t_sec, z_audio in audio_bins:
            if z_audio > 1.2:
                candidates.append({"peak_sec": t_sec, "score": z_audio, "kind": "audio_spike"})

    events = _merge_nms_events(candidates, duration=duration, top_k=top_k, window_pad_sec=window_pad_sec)
    return {
        "ok": True,
        "path": str(path),
        "duration_sec": info["duration_sec"],
        "fps": info["fps"],
        "width": info["width"],
        "height": info["height"],
        "audio_indexed": audio_indexed,
        "events": events,
    }
