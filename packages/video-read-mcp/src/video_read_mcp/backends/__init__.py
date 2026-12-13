"""Backend factory for video-read-mcp."""

from __future__ import annotations

from ..config import RuntimeConfig
from .base import VideoBackend
from .gemini_backend import GeminiBackend
from .ollama_backend import OllamaBackend
from .openai_backend import OpenAIBackend
from .remote_omni import RemoteOmniBackend

SUPPORTED_BACKENDS = ("remote_omni", "gemini", "openai", "ollama")


def create_backend(name: str | None, cfg: RuntimeConfig) -> VideoBackend:
    """Instantiate the requested backend using RuntimeConfig."""
    chosen = (name or cfg.backend or "remote_omni").strip().lower()
    if chosen == "remote_omni":
        return RemoteOmniBackend(endpoint_url=cfg.endpoint_url, api_key=cfg.api_key)
    if chosen == "gemini":
        return GeminiBackend(api_key=cfg.api_key, model=cfg.model)
    if chosen == "openai":
        return OpenAIBackend(api_key=cfg.api_key, model=cfg.model)
    if chosen == "ollama":
        return OllamaBackend(host=cfg.ollama_host, model=cfg.model)
    raise ValueError(f"Unsupported backend '{chosen}'. Choose from: {', '.join(SUPPORTED_BACKENDS)}")
