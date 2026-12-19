"""Configuration management for agents-ears.

``ears.json`` lives on the host root next to ``voice.json``/``mcp.json`` —
STT model dirs and capture settings are host infra, not workspace data.
``AGENTS_EARS_CONFIG`` overrides for tests and standalone use.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    from agents_workspace import Host
except ImportError:  # pragma: no cover - agents-workspace is a hard dep
    Host = None  # type: ignore[assignment]


def _fallback_host_dir() -> Path:
    raw = os.environ.get("AGENTS_HOST_DIR", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".agents"


def host_dir() -> Path:
    if Host is not None:
        return Path(Host.from_env().dir)
    return _fallback_host_dir()


def config_file() -> Path:
    override = os.environ.get("AGENTS_EARS_CONFIG")
    if override:
        return Path(override)
    return host_dir() / "ears.json"


def index_file() -> Path:
    override = os.environ.get("AGENTS_EARS_INDEX")
    if override:
        return Path(override)
    return host_dir() / "ears_index.db"


@dataclass
class EarsConfig:
    sample_rate: int = 16000
    channels: int = 1
    stt_backend: str = "sherpa-onnx"
    stt_model_dir: str = ""
    language: str = "de-en"
    keywords: list = field(default_factory=lambda: ["HEY KLANKER"])
    keyword_threshold: float = 0.25
    keyword_boost: float = 1.5
    ocr_enabled: bool = True
    consent_poll_interval_s: float = 2.0
    loopback_enabled: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "EarsConfig":
        if not isinstance(data, dict):
            return cls()
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {}
        for key, value in data.items():
            if key in known:
                kwargs[key] = value
        cfg = cls(**kwargs)
        cfg.keywords = [str(k) for k in (cfg.keywords or []) if str(k).strip()]
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: Path | None = None) -> EarsConfig:
    target = path or config_file()
    try:
        raw = target.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return EarsConfig()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return EarsConfig()
    return EarsConfig.from_dict(data)


def save_config(cfg: EarsConfig, path: Path | None = None) -> Path:
    target = path or config_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return target


def update_config(path: Path | None = None, **fields) -> EarsConfig:
    cfg = load_config(path)
    data = cfg.to_dict()
    for key, value in fields.items():
        if key not in data:
            raise KeyError(f"unknown ears config key: {key}")
        data[key] = value
    cfg = EarsConfig.from_dict(data)
    save_config(cfg, path)
    return cfg
