"""Tests for zero-GPU CPU Event Radar (`video_index`) and `get_video_info`."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from video_read_mcp.indexer import get_video_info, index_video_events


def _make_flash_video(path: Path, flash_start: float = 3.0, flash_end: float = 3.5, dur: float = 6.0) -> Path:
    fps = 12
    w, h = 320, 240
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(fps * dur)):
        t = i / fps
        if flash_start <= t <= flash_end:
            frame = np.full((h, w, 3), (30, 30, 240), dtype=np.uint8)
            cv2.rectangle(frame, (80, 60), (240, 180), (255, 255, 255), -1)
        else:
            frame = np.full((h, w, 3), (60, 30, 20), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_get_video_info(tmp_path: Path) -> None:
    clip = _make_flash_video(tmp_path / "flash.mp4")
    info = get_video_info(str(clip))
    assert info["ok"] is True
    assert 5.8 <= info["duration_sec"] <= 6.2
    assert info["width"] == 320 and info["height"] == 240

    missing = get_video_info(str(tmp_path / "does_not_exist.mp4"))
    assert missing["ok"] is False


def test_index_video_events_detects_flash(tmp_path: Path) -> None:
    clip = _make_flash_video(tmp_path / "flash.mp4", flash_start=3.0, flash_end=3.5, dur=6.0)
    res = index_video_events(str(clip), top_k=3, sample_fps=4.0, window_pad_sec=1.0)
    assert res["ok"] is True
    assert len(res["events"]) >= 1
    assert any(
        ev["kind"] in ("visual_spike", "scene_cut")
        and ev["start_sec"] <= 3.7
        and ev["end_sec"] >= 2.3
        for ev in res["events"]
    ), f"Expected spike covering t=3.0s, got {res['events']}"
