"""Contract tests for Ollama, Gemini, OpenAI, and factory routing in video_read_mcp.backends."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI, Request

from video_read_mcp.backends import SUPPORTED_BACKENDS, create_backend
from video_read_mcp.config import RuntimeConfig


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_clip(path: Path, dur: float = 5.0, fps: int = 10) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(int(dur * fps)):
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        cv2.circle(frame, (30 + i * 4, 120), 18, (0, 220, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def _start_mock_ollama(port: int, captured: list[dict]) -> None:
    app = FastAPI()

    @app.get("/api/tags")
    def tags():
        return {"models": [{"name": "qwen2.5vl:7b"}, {"name": "minicpm-v:8b"}]}

    @app.post("/api/chat")
    async def chat(req: Request):
        body = await req.json()
        captured.append(body)
        n_imgs = len(body["messages"][0]["images"])
        return {"message": {"content": f"Mock Ollama analyzed {n_imgs} in-memory frames."}}

    threading.Thread(
        target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="error"),
        daemon=True,
    ).start()
    time.sleep(0.6)


def test_ollama_backend_in_memory_sampling(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "ollama_test.mp4", dur=5.0, fps=10)
    captured: list[dict] = []
    port = _free_port()
    _start_mock_ollama(port, captured)

    cfg = RuntimeConfig(backend="ollama", ollama_host=f"http://127.0.0.1:{port}", model="qwen2.5vl:7b")
    be = create_backend(None, cfg)

    h = be.health()
    assert h["status"] == "ok" and "qwen2.5vl:7b" in h["available_models"]

    before_files = set(tmp_path.iterdir())
    res = be.analyze(str(clip), "Describe motion.", fps=6.0, start_sec=1.0, end_sec=4.0)
    after_files = set(tmp_path.iterdir())

    # Confirm zero screenshots written to disk and frames capped at <= 12
    assert before_files == after_files
    assert res["used_audio"] is False
    assert 2 <= res["frames_sent"] <= 12
    assert len(captured) == 1
    assert len(captured[0]["messages"][0]["images"]) == res["frames_sent"]


def test_cloud_backends_require_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_backend("gemini", RuntimeConfig())

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        create_backend("openai", RuntimeConfig())

    with pytest.raises(ValueError, match="Unsupported backend"):
        create_backend("unknown_backend", RuntimeConfig())

    assert set(SUPPORTED_BACKENDS) == {"remote_omni", "gemini", "openai", "ollama"}


def test_gemini_and_openai_instantiation_with_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-oa-key")
    g = create_backend("gemini", RuntimeConfig())
    o = create_backend("openai", RuntimeConfig())
    assert g.name == "gemini" and g.model == "gemini-2.5-flash"
    assert o.name == "openai" and o.model == "gpt-6.3-astra"
    assert json.loads(json.dumps({"g": g.name, "o": o.name})) == {"g": "gemini", "o": "openai"}
