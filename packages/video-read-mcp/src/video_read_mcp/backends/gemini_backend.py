"""Google Gemini API native video + audio backend."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .base import VideoBackend


class GeminiBackend(VideoBackend):
    """Uses Gemini Files API + generateContent with optional video clipping metadata."""

    name = "gemini"

    def __init__(self, api_key: str = "", model: str = "") -> None:
        self.api_key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        self.model = model.strip() or "gemini-2.5-flash"
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for the gemini backend.")

    def _client(self) -> Any:
        from google import genai

        return genai.Client(api_key=self.api_key)

    def health(self) -> dict[str, Any]:
        _ = self._client()
        return {"status": "ok", "backend": self.name, "model": self.model}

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
        from google.genai import types

        t0 = time.perf_counter()
        client = self._client()
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Gemini backend currently requires a local file path: {path}")

        uploaded = client.files.upload(file=str(path))
        try:
            while getattr(uploaded.state, "name", "") == "PROCESSING":
                time.sleep(1.5)
                uploaded = client.files.get(name=uploaded.name)
            if getattr(uploaded.state, "name", "") == "FAILED":
                raise RuntimeError(f"Gemini file processing failed for {path.name}")

            vmeta_kwargs: dict[str, Any] = {"fps": float(fps)}
            if start_sec is not None:
                vmeta_kwargs["start_offset"] = f"{float(start_sec):.2f}s"
            if end_sec is not None:
                vmeta_kwargs["end_offset"] = f"{float(end_sec):.2f}s"

            video_part = types.Part(
                file_data=types.FileData(file_uri=uploaded.uri, mime_type=uploaded.mime_type or "video/mp4"),
                video_metadata=types.VideoMetadata(**vmeta_kwargs),
            )
            resp = client.models.generate_content(
                model=self.model,
                contents=[video_part, prompt],
                config=types.GenerateContentConfig(max_output_tokens=int(max_new_tokens)),
            )
            return {
                "answer": (resp.text or "").strip(),
                "model": self.model,
                "fps_sampled": fps,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "used_audio": use_audio,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        finally:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass
