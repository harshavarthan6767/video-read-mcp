"""Abstract base class for pluggable video-language backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class VideoBackend(ABC):
    """Unified interface for Colab/vLLM-Omni, Gemini, OpenAI, and Ollama backends."""

    name: str = "base"

    @abstractmethod
    def health(self) -> dict[str, Any]:
        """Check connectivity / credentials and return backend status metadata."""

    @abstractmethod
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
        """Run video (+ optional audio) inference over full video or [start_sec, end_sec]."""

    def timeline(
        self,
        source: str,
        focus: str = "all visual actions, scene transitions, on-screen text, and audio/speech events",
        fps: float = 1.0,
        use_audio: bool = True,
    ) -> dict[str, Any]:
        """Default structured timeline implementation built on top of `analyze()`."""
        prompt = (
            f"Analyze the entire video and audio track focusing on: {focus}. "
            "Return a clean chronological timeline as a JSON array where each item has "
            '{"start_sec": float, "end_sec": float, "visual": str, "audio": str, "event": str}.'
        )
        return self.analyze(
            source=source,
            prompt=prompt,
            fps=fps,
            start_sec=None,
            end_sec=None,
            use_audio=use_audio,
            max_pixels=360 * 420,
            max_new_tokens=900,
        )
