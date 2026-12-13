"""100% local Ollama vision fallback backend (qwen2.5vl / minicpm-v)."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
import httpx

from .base import VideoBackend


def _sample_window_jpeg_b64(
    video_path: Path,
    fps: float,
    start_sec: float | None,
    end_sec: float | None,
    max_frames: int = 12,
) -> list[str]:
    """Sample frames in memory from [start_sec, end_sec] without saving screenshots to disk."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = (total / native_fps) if native_fps > 0 else 0.0
        s = max(0.0, float(start_sec)) if start_sec is not None else 0.0
        e = min(dur, float(end_sec)) if end_sec is not None else dur
        if e <= s or total <= 0:
            raise RuntimeError(f"Invalid video window [{s}, {e}] for {video_path}")

        desired = min(max_frames, max(2, int(round((e - s) * max(fps, 0.5)))))
        f_start = min(total - 1, max(0, int(round(s * native_fps))))
        f_end = min(total - 1, max(f_start + 1, int(round(e * native_fps))))
        indices = sorted({int(round(f_start + i * (f_end - f_start) / (desired - 1))) for i in range(desired)})

        encoded: list[str] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if max(h, w) > 640:
                scale = 640.0 / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_enc:
                encoded.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        return encoded
    finally:
        cap.release()


class OllamaBackend(VideoBackend):
    """Offline fallback sending in-memory sampled segment frames to a local Ollama VLM."""

    name = "ollama"

    def __init__(self, host: str = "http://127.0.0.1:11434", model: str = "") -> None:
        self.host = host.strip().rstrip("/") or "http://127.0.0.1:11434"
        self.model = model.strip() or "qwen2.5vl:7b"

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.host}/api/tags")
            resp.raise_for_status()
            tags = [m.get("name") for m in resp.json().get("models", [])]
        return {"status": "ok", "backend": self.name, "model": self.model, "available_models": tags}

    def analyze(
        self,
        source: str,
        prompt: str,
        fps: float = 1.5,
        start_sec: float | None = None,
        end_sec: float | None = None,
        use_audio: bool = True,
        max_pixels: int = 360 * 420,
        max_new_tokens: int = 512,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Ollama backend requires a local file path: {path}")

        images = _sample_window_jpeg_b64(path, fps=fps, start_sec=start_sec, end_sec=end_sec)
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"These {len(images)} chronological frames are sampled at ~{fps:.1f} FPS "
                        f"from {start_sec or 0.0:.1f}s onward (note: Ollama vision mode has no audio track).\n{prompt}"
                    ),
                    "images": images,
                }
            ],
            "options": {"num_predict": int(max_new_tokens)},
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        return {
            "answer": data.get("message", {}).get("content", "").strip(),
            "model": self.model,
            "fps_sampled": fps,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "used_audio": False,
            "frames_sent": len(images),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
