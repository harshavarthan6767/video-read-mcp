"""OpenAI Responses API backend (`gpt-6.3-astra`)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .base import VideoBackend


class OpenAIBackend(VideoBackend):
    """Sends native video to OpenAI Responses API (`gpt-6.3-astra` or configured model)."""

    name = "openai"

    def __init__(self, api_key: str = "", model: str = "") -> None:
        self.api_key = api_key.strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        self.model = model.strip() or "gpt-6.3-astra"
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai backend.")

    def _client(self) -> Any:
        from openai import OpenAI

        return OpenAI(api_key=self.api_key)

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
        t0 = time.perf_counter()
        client = self._client()
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"OpenAI backend currently requires a local file path: {path}")

        window_note = ""
        if start_sec is not None or end_sec is not None:
            window_note = (
                f"Focus specifically on the interval from {start_sec or 0.0:.1f}s to "
                f"{f'{end_sec:.1f}s' if end_sec is not None else 'end'} at ~{fps:.1f} FPS.\n"
            )

        with path.open("rb") as fh:
            uploaded = client.files.create(file=fh, purpose="user_data")

        try:
            resp = client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_video", "file_id": uploaded.id},
                            {"type": "input_text", "text": f"{window_note}{prompt}"},
                        ],
                    }
                ],
                max_output_tokens=int(max_new_tokens),
            )
            text = getattr(resp, "output_text", None) or str(resp)
            return {
                "answer": text.strip(),
                "model": self.model,
                "fps_sampled": fps,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "used_audio": use_audio,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        finally:
            try:
                client.files.delete(uploaded.id)
            except Exception:
                pass
