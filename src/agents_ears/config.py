"""Configuration for agents-ears.

ears.json lives on the host root next to mcp.json/secrets.json — model
dirs and watcher policy are host infra, not workspace data.
AGENTS_EARS_CONFIG overrides for tests and standalone use.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

try:
    from agents_workspace import Host
except ImportError:
    Host = None  # type: ignore[assignment]


def _fallback_host_dir() -> Path:
    raw = os.environ.get("AGENTS_HOST_DIR", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".agents"


def config_file() -> Path:
    override = os.environ.get("AGENTS_EARS_CONFIG")
    if override:
        return Path(override)
    if Host is not None:
        return Host.from_env().dir / "ears.json"
    return _fallback_host_dir() / "ears.json"


def topics_dir() -> Path:
    """Transient event spool — host-local, never synced."""
    override = os.environ.get("AGENTS_EARS_TOPICS")
    if override:
        return Path(override)
    if Host is not None:
        return Host.from_env().dir / "run" / "ears_topics"
    return _fallback_host_dir() / "run" / "ears_topics"


# Built-in meeting process allowlist — binary basenames that hold the mic
# during calls. Extend via ears.json "meeting_allowlist".
DEFAULT_MEETING_ALLOWLIST: List[str] = [
    "ms-teams.exe",
    "teams.exe",
    "zoom.exe",
    "cpthost.exe",
    "webexmta.exe",
    "slack.exe",
    "discord.exe",
]


@dataclass
class EarsConfig:
    """Host-local ears configuration.

    models_dir points at a directory containing the sherpa-onnx model
    packs (instance-global weights, never per-workspace). Layout:

        <models_dir>/kws/       encoder/decoder/joiner/tokens + keywords.txt
        <models_dir>/asr-streaming/   streaming zipformer pack
        <models_dir>/asr-offline/     offline pack (whisper etc.)
        <models_dir>/vad/silero_vad.onnx
    """

    models_dir: str = ""
    keyword: str = "HEY KLANKER"
    keywords_file: str = ""  # defaults to <models_dir>/kws/keywords.txt
    meeting_allowlist: List[str] = field(default_factory=lambda: list(DEFAULT_MEETING_ALLOWLIST))
    watch_enabled: bool = False
    watch_interval_s: float = 2.0
    num_threads: int = 4
    # Batch-STT backend: 'sherpa' (local whisper pack) or 'eureka'
    # (llb-serve --ear, Qwen3-ASR). Streaming/VAD/KWS stay sherpa —
    # eureka --ear is a batch surface.
    stt_backend: str = "sherpa"
    eureka_url: str = ""  # e.g. http://127.0.0.1:8787

    def models_path(self) -> Optional[Path]:
        raw = (self.models_dir or os.environ.get("AGENTS_EARS_MODELS") or "").strip()
        if not raw:
            return None
        return Path(raw).expanduser()

    def keywords_path(self) -> Optional[Path]:
        if self.keywords_file.strip():
            return Path(self.keywords_file).expanduser()
        root = self.models_path()
        if root is None:
            return None
        return root / "kws" / "keywords.txt"

    def to_dict(self) -> dict:
        return {
            "models_dir": self.models_dir,
            "keyword": self.keyword,
            "keywords_file": self.keywords_file,
            "meeting_allowlist": self.meeting_allowlist,
            "watch_enabled": self.watch_enabled,
            "watch_interval_s": self.watch_interval_s,
            "num_threads": self.num_threads,
            "stt_backend": self.stt_backend,
            "eureka_url": self.eureka_url,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EarsConfig":
        allowlist = data.get("meeting_allowlist")
        return cls(
            models_dir=str(data.get("models_dir", "")).strip(),
            keyword=str(data.get("keyword") or "HEY KLANKER").strip(),
            keywords_file=str(data.get("keywords_file", "")).strip(),
            meeting_allowlist=(
                [str(x).strip().lower() for x in allowlist if str(x).strip()]
                if isinstance(allowlist, list) and allowlist
                else list(DEFAULT_MEETING_ALLOWLIST)
            ),
            watch_enabled=bool(data.get("watch_enabled", False)),
            watch_interval_s=float(data.get("watch_interval_s", 2.0)),
            num_threads=int(data.get("num_threads", 4)),
            stt_backend=str(data.get("stt_backend", "sherpa")).strip() or "sherpa",
            eureka_url=str(data.get("eureka_url", "")).strip(),
        )


def load_config() -> EarsConfig:
    cfg = EarsConfig()
    f = config_file()
    if f.is_file():
        try:
            cfg = EarsConfig.from_dict(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    if os.environ.get("AGENTS_EARS_MODELS"):
        cfg.models_dir = os.environ["AGENTS_EARS_MODELS"].strip()
    if os.environ.get("AGENTS_EARS_KEYWORD"):
        cfg.keyword = os.environ["AGENTS_EARS_KEYWORD"].strip()
    if os.environ.get("AGENTS_EARS_WATCH") in ("1", "true", "on"):
        cfg.watch_enabled = True
    if os.environ.get("AGENTS_EARS_STT_BACKEND"):
        cfg.stt_backend = os.environ["AGENTS_EARS_STT_BACKEND"].strip()
    if os.environ.get("AGENTS_EUREKA_URL"):
        cfg.eureka_url = os.environ["AGENTS_EUREKA_URL"].strip()
    return cfg


def save_config(**fields) -> EarsConfig:
    cfg = load_config()
    for key, val in fields.items():
        if val is None or not hasattr(cfg, key):
            continue
        if key == "meeting_allowlist":
            val = [str(x).strip().lower() for x in val if str(x).strip()] or list(DEFAULT_MEETING_ALLOWLIST)
        elif key in ("models_dir", "keyword", "keywords_file", "stt_backend", "eureka_url"):
            val = str(val).strip()
        elif key == "watch_enabled":
            val = bool(val)
        elif key == "watch_interval_s":
            val = float(val)
        elif key == "num_threads":
            val = int(val)
        setattr(cfg, key, val)
    f = config_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return cfg
