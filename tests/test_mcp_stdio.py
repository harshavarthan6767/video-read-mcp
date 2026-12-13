"""End-to-end stdio tests for all 6 MCP tools in video_read_mcp.server."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_clip(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240))
    for i in range(45):
        frame = np.full((240, 320, 3), 25, dtype=np.uint8)
        cv2.circle(frame, (30 + i * 5, 120), 20, (0, 200, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def _start_mock_server(port: int) -> None:
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "model": "mock-qwen2.5-omni-3b"}

    @app.post("/analyze")
    async def analyze(
        file: UploadFile = File(...),
        prompt: str = Form(...),
        fps: float = Form(1.5),
        start_sec: float | None = Form(None),
        end_sec: float | None = Form(None),
        use_audio: bool = Form(True),
        max_pixels: int = Form(360 * 420),
        max_new_tokens: int = Form(512),
    ):
        data = await file.read()
        return {
            "answer": f"Mock analyzed {len(data)} bytes at fps={fps} window=({start_sec},{end_sec}): {prompt}",
            "model": "mock-qwen2.5-omni-3b",
            "fps_sampled": fps,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "used_audio": use_audio,
        }

    @app.post("/timeline")
    async def timeline(
        file: UploadFile = File(...),
        focus: str = Form(...),
        fps: float = Form(1.0),
        use_audio: bool = Form(True),
    ):
        data = await file.read()
        return {
            "answer": json.dumps([{"start_sec": 0.0, "end_sec": 3.0, "visual": "circle", "audio": "none", "event": "move"}]),
            "bytes_received": len(data),
            "focus": focus,
        }

    threading.Thread(
        target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="error"),
        daemon=True,
    ).start()
    time.sleep(0.8)


async def _exercise_mcp(clip_path: Path, cfg_path: Path, port: int) -> None:
    env = dict(os.environ)
    env["VIDEO_READ_MCP_CONFIG"] = str(cfg_path)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "video_read_mcp.server"],
        env=env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert names == {
                "configure_backend",
                "get_video_info",
                "video_index",
                "video_read",
                "watch_video",
                "extract_video_timeline",
            }

            info = json.loads((await session.call_tool("get_video_info", {"video_path": str(clip_path)})).content[0].text)
            assert info["ok"] is True and info["frame_count"] == 45

            idx_res = json.loads((await session.call_tool("video_index", {"video_path": str(clip_path)})).content[0].text)
            assert idx_res["ok"] is True and len(idx_res["events"]) >= 1

            cfg = json.loads(
                (
                    await session.call_tool(
                        "configure_backend",
                        {"backend": "remote_omni", "endpoint_url": f"http://127.0.0.1:{port}"},
                    )
                ).content[0].text
            )
            assert cfg["ok"] is True and cfg["health"]["model"] == "mock-qwen2.5-omni-3b"

            vr_bad = json.loads(
                (
                    await session.call_tool(
                        "video_read",
                        {"source": str(clip_path), "start": 2.0, "end": 1.0, "question": "bad"},
                    )
                ).content[0].text
            )
            assert vr_bad["ok"] is False

            vr = json.loads(
                (
                    await session.call_tool(
                        "video_read",
                        {"source": str(clip_path), "start": 0.5, "end": 2.0, "question": "Zoom check", "fps": 5.0},
                    )
                ).content[0].text
            )
            assert vr["ok"] is True and vr["fps_sampled"] == 5.0 and vr["start_sec"] == 0.5

            wv = json.loads(
                (await session.call_tool("watch_video", {"source": str(clip_path), "question": "Full check"})).content[0].text
            )
            assert wv["ok"] is True and wv["fps_sampled"] == 1.5

            tl = json.loads((await session.call_tool("extract_video_timeline", {"source": str(clip_path)})).content[0].text)
            assert tl["ok"] is True


def test_mcp_stdio_all_tools(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "mcp_test.mp4")
    cfg = tmp_path / "mcp_config.json"
    port = _free_port()
    _start_mock_server(port)
    asyncio.run(_exercise_mcp(clip, cfg, port))
