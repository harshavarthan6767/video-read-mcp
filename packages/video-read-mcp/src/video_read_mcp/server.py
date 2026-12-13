"""MCP server exposing zero-GPU CPU Event Radar + pluggable video_read tools."""

import json
from typing import Optional

from mcp.server.fastmcp import FastMCP

from .backends import SUPPORTED_BACKENDS, create_backend
from .config import RuntimeConfig, load_config, save_config
from .indexer import get_video_info as _get_video_info
from .indexer import index_video_events as _index_video_events

mcp = FastMCP("video-read-mcp")


@mcp.tool()
def configure_backend(
    backend: str = "remote_omni",
    endpoint_url: str = "",
    api_key: str = "",
    model: str = "",
    ollama_host: str = "http://127.0.0.1:11434",
) -> str:
    """Select and validate the active video backend (remote_omni, gemini, openai, ollama)."""
    chosen = backend.strip().lower()
    if chosen not in SUPPORTED_BACKENDS:
        return json.dumps({"ok": False, "error": f"Unknown backend '{chosen}'. Supported: {SUPPORTED_BACKENDS}"})

    cfg = RuntimeConfig(
        backend=chosen,
        endpoint_url=endpoint_url.strip().rstrip("/"),
        api_key=api_key.strip(),
        model=model.strip(),
        ollama_host=ollama_host.strip().rstrip("/") or "http://127.0.0.1:11434",
    )
    try:
        inst = create_backend(chosen, cfg)
        health = inst.health()
    except Exception as exc:
        return json.dumps({"ok": False, "backend": chosen, "error": str(exc)}, indent=2)

    saved_path = save_config(cfg)
    return json.dumps({"ok": True, "backend": chosen, "config_path": str(saved_path), "health": health}, indent=2)


@mcp.tool()
def get_video_info(video_path: str) -> str:
    """Inspect local video metadata (duration, fps, resolution, frame count) without taking screenshots."""
    return json.dumps(_get_video_info(video_path), indent=2)


@mcp.tool()
def video_index(
    video_path: str,
    top_k: int = 5,
    sample_fps: float = 4.0,
    window_pad_sec: float = 1.0,
) -> str:
    """Run deterministic CPU Event Radar to locate visual motion spikes, scene cuts, and audio peaks."""
    return json.dumps(
        _index_video_events(video_path, top_k=top_k, sample_fps=sample_fps, window_pad_sec=window_pad_sec),
        indent=2,
    )


@mcp.tool()
def video_read(
    source: str,
    start: float,
    end: float,
    question: str,
    fps: float = 5.0,
    use_audio: bool = True,
    max_pixels: int = 560 * 420,
    backend: Optional[str] = None,
) -> str:
    """Inspect a targeted [start, end] second window at high FPS and resolution (Astra video_read style)."""
    if end <= start:
        return json.dumps({"ok": False, "error": "end must be greater than start"})
    try:
        inst = create_backend(backend, load_config())
        res = inst.analyze(
            source=source,
            prompt=question,
            fps=fps,
            start_sec=start,
            end_sec=end,
            use_audio=use_audio,
            max_pixels=max_pixels,
            max_new_tokens=512,
        )
        return json.dumps({"ok": True, "backend": inst.name, **res}, indent=2)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, indent=2)


@mcp.tool()
def watch_video(
    source: str,
    question: str,
    fps: float = 1.5,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    use_audio: bool = True,
    max_new_tokens: int = 512,
    backend: Optional[str] = None,
) -> str:
    """Watch and analyze an entire video + audio stream (or optional time span) without screenshots."""
    try:
        inst = create_backend(backend, load_config())
        res = inst.analyze(
            source=source,
            prompt=question,
            fps=fps,
            start_sec=start_sec,
            end_sec=end_sec,
            use_audio=use_audio,
            max_pixels=360 * 420,
            max_new_tokens=max_new_tokens,
        )
        return json.dumps({"ok": True, "backend": inst.name, **res}, indent=2)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, indent=2)


@mcp.tool()
def extract_video_timeline(
    source: str,
    focus: str = "all visual actions, scene transitions, on-screen text, and audio/speech events",
    fps: float = 1.0,
    use_audio: bool = True,
    backend: Optional[str] = None,
) -> str:
    """Extract a structured chronological timeline of visual and audio events from a video."""
    try:
        inst = create_backend(backend, load_config())
        res = inst.timeline(source=source, focus=focus, fps=fps, use_audio=use_audio)
        return json.dumps({"ok": True, "backend": inst.name, **res}, indent=2)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, indent=2)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
