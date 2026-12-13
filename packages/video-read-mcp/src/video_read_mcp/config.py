"""Configuration persistence and environment resolution for video-read-mcp."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


DEFAULT_CONFIG_PATH = Path.home() / ".config" / "video-read-mcp" / "config.json"


def get_config_path() -> Path:
    """Return active config path, overridable via VIDEO_READ_MCP_CONFIG."""
    override = os.environ.get("VIDEO_READ_MCP_CONFIG", "").strip()
    return Path(override).expanduser() if override else DEFAULT_CONFIG_PATH


@dataclass
class RuntimeConfig:
    """Active backend selection and connection settings."""

    backend: str = "remote_omni"
    endpoint_url: str = ""
    api_key: str = ""
    model: str = ""
    ollama_host: str = "http://127.0.0.1:11434"


def load_config() -> RuntimeConfig:
    """Load saved config file and overlay environment variables."""
    cfg = RuntimeConfig()
    path = get_config_path()
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            cfg.backend = str(raw.get("backend", cfg.backend)).strip() or cfg.backend
            cfg.endpoint_url = str(raw.get("endpoint_url", "")).strip().rstrip("/")
            cfg.api_key = str(raw.get("api_key", "")).strip()
            cfg.model = str(raw.get("model", "")).strip()
            cfg.ollama_host = str(raw.get("ollama_host", cfg.ollama_host)).strip().rstrip("/")
        except Exception:
            pass

    if env_backend := os.environ.get("VIDEO_READ_BACKEND", "").strip():
        cfg.backend = env_backend
    if env_ep := os.environ.get("OMNI_VIDEO_ENDPOINT", "").strip():
        cfg.endpoint_url = env_ep.rstrip("/")
    if env_key := os.environ.get("OMNI_VIDEO_API_KEY", "").strip():
        cfg.api_key = env_key
    if env_ollama_host := os.environ.get("OLLAMA_HOST", "").strip():
        cfg.ollama_host = env_ollama_host.rstrip("/")
    if env_ollama_model := os.environ.get("OLLAMA_MODEL", "").strip():
        if cfg.backend == "ollama" and not cfg.model:
            cfg.model = env_ollama_model

    return cfg


def save_config(cfg: RuntimeConfig) -> Path:
    """Persist RuntimeConfig cleanly to disk."""
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return path
