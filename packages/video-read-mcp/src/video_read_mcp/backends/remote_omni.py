"""HTTP client backend for Colab FastAPI tunnel or self-hosted vLLM-Omni."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from .base import VideoBackend


class RemoteOmniBackend(VideoBackend):
    """Talks to Colab FastAPI (`colab_omni_server.ipynb`) or vLLM-Omni proxy."""

    name = "remote_omni"

    def __init__(self, endpoint_url: str, api_key: str = "") -> None:
        self.endpoint_url = endpoint_url.strip().rstrip("/")
        self.api_key = api_key.strip()
        if not self.endpoint_url:
            raise ValueError(
                "No remote_omni endpoint configured. Run notebooks/colab_omni_server.ipynb "
                "and call configure_backend(backend='remote_omni', endpoint_url=...)."
            )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{self.endpoint_url}/health", headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    def _post_form(self, route: str, source: str, form_data: dict[str, Any], timeout_sec: float = 300.0) -> dict[str, Any]:
        clean = {k: str(v) for k, v in form_data.items() if v is not None}
        url = f"{self.endpoint_url}{route}"
        is_url = source.startswith("http://") or source.startswith("https://")
        with httpx.Client(timeout=timeout_sec) as client:
            if is_url:
                clean["video_url"] = source
                resp = client.post(url, data=clean, headers=self._headers())
            else:
                path = Path(source).expanduser()
                if not path.is_file():
                    raise FileNotFoundError(f"Video file not found: {path}")
                with path.open("rb") as fh:
                    resp = client.post(url, data=clean, files={"file": (path.name, fh, "video/mp4")}, headers=self._headers())
        resp.raise_for_status()
        return resp.json()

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
        return self._post_form(
            "/analyze",
            source=source,
            form_data={
                "prompt": prompt,
                "fps": fps,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "use_audio": use_audio,
                "max_pixels": max_pixels,
                "max_new_tokens": max_new_tokens,
            },
        )

    def timeline(
        self,
        source: str,
        focus: str = "all visual actions, scene transitions, on-screen text, and audio/speech events",
        fps: float = 1.0,
        use_audio: bool = True,
    ) -> dict[str, Any]:
        return self._post_form(
            "/timeline",
            source=source,
            form_data={"focus": focus, "fps": fps, "use_audio": use_audio},
        )
