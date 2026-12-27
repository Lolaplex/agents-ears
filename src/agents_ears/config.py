"""Configuration management for agents-ears.

``ears.json`` lives on the host root next to ``voice.json``/``mcp.json`` —
STT model dirs and capture settings are host infra, not workspace data.
``AGENTS_EARS_CONFIG`` overrides for tests and standalone use.

``models_dir`` points at a directory containing the sherpa-onnx model
packs (instance-global weights, never per-workspace). Layout:

    <models_dir>/kws/            encoder/decoder/joiner/tokens + keywords.txt
    <models_dir>/asr-streaming/  streaming zipformer pack
    <models_dir>/asr-offline/    offline pack (whisper etc.)
    <models_dir>/vad/silero_vad.onnx
    <models_dir>/speaker/        speaker-embedding pack (diarization)
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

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
    """Transcripts are personal: they live with the owner, not on the host.

    An index from before that rule is moved there on first use.
    """
    override = os.environ.get("AGENTS_EARS_INDEX")
    if override:
        return Path(override)
    old = host_dir() / "ears_index.db"
    if Host is None:
        return old
    path = Path(Host.from_env().ensure_owner_user().dir) / "ears_index.db"
    if old.is_file() and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # The write-ahead log holds recent rows, so it moves first.
        for suffix in ("-wal", "-shm", ""):
            part = old.with_name(old.name + suffix)
            if part.is_file():
                part.replace(path.with_name(path.name + suffix))
    return path


def topics_dir() -> Path:
    """Transient event spool — host-local, never synced."""
    override = os.environ.get("AGENTS_EARS_TOPICS")
    if override:
        return Path(override)
    return host_dir() / "run" / "ears_topics"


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
    sample_rate: int = 16000
    channels: int = 1
    # Batch-STT backend: 'sherpa'/'sherpa-onnx' (local whisper pack) or
    # 'eureka' (llb-serve --ear, Qwen3-ASR). Streaming/VAD/KWS stay
    # sherpa — eureka --ear is a batch surface.
    stt_backend: str = "sherpa-onnx"
    eureka_url: str = ""  # e.g. http://127.0.0.1:8787
    transcribe_provider: str = ""  # "" = automatic: eureka, groq, openai, local
    language: str = "de-en"
    models_dir: str = ""
    keyword: str = "HEY KLANKER"
    keywords: list = field(default_factory=lambda: ["HEY KLANKER"])
    keywords_file: str = ""  # defaults to <models_dir>/kws/keywords.txt
    keyword_threshold: float = 0.25
    keyword_boost: float = 1.5
    num_threads: int = 4
    ocr_enabled: bool = True
    loopback_enabled: bool = False
    meeting_allowlist: List[str] = field(
        default_factory=lambda: list(DEFAULT_MEETING_ALLOWLIST)
    )
    watch_enabled: bool = False
    watch_interval_s: float = 2.0
    consent_poll_interval_s: float = 2.0

    def models_path(self) -> Optional[Path]:
        raw = (self.models_dir or os.environ.get("AGENTS_EARS_MODELS") or "").strip()
        if not raw:
            return None
        return Path(raw).expanduser()

    # Back-compat alias for the stt_model_dir key the v0.1 config wrote.
    @property
    def stt_model_dir(self) -> str:
        return self.models_dir

    def keywords_path(self) -> Optional[Path]:
        if self.keywords_file.strip():
            return Path(self.keywords_file).expanduser()
        root = self.models_path()
        if root is None:
            return None
        return root / "kws" / "keywords.txt"

    @classmethod
    def from_dict(cls, data: dict) -> "EarsConfig":
        if not isinstance(data, dict):
            return cls()
        data = dict(data)
        # v0.1 wrote stt_model_dir; models_dir is canonical now.
        if not data.get("models_dir") and data.get("stt_model_dir"):
            data["models_dir"] = data.pop("stt_model_dir")
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {}
        for key, value in data.items():
            if key in known:
                kwargs[key] = value
        cfg = cls(**kwargs)
        cfg.keywords = [str(k) for k in (cfg.keywords or []) if str(k).strip()]
        cfg.keyword = str(cfg.keyword or "HEY KLANKER").strip()
        allowlist = cfg.meeting_allowlist
        cfg.meeting_allowlist = (
            [str(x).strip().lower() for x in allowlist if str(x).strip()]
            if isinstance(allowlist, list) and allowlist
            else list(DEFAULT_MEETING_ALLOWLIST)
        )
        cfg.stt_backend = str(cfg.stt_backend or "sherpa-onnx").strip() or "sherpa-onnx"
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: Path | None = None) -> EarsConfig:
    target = path or config_file()
    try:
        raw = target.read_text(encoding="utf-8")
    except (OSError, ValueError):
        data = {}
    else:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
    cfg = EarsConfig.from_dict(data)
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


def save_config(cfg: EarsConfig, path: Path | None = None) -> Path:
    target = path or config_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def update_config(path: Path | None = None, **fields) -> EarsConfig:
    """Their-style setter: unknown keys are a hard error."""
    cfg = load_config(path)
    data = cfg.to_dict()
    # kwarg conveniences from the v0.1 lane: --models-dir/--keyword map onto
    # dataclass fields; stt_model_dir maps onto models_dir.
    if "stt_model_dir" in fields:
        fields["models_dir"] = fields.pop("stt_model_dir")
    for key, value in fields.items():
        if key not in data:
            raise KeyError(f"unknown ears config key: {key}")
        if value is None:
            continue
        if key == "meeting_allowlist":
            value = [str(x).strip().lower() for x in value if str(x).strip()] or list(
                DEFAULT_MEETING_ALLOWLIST
            )
        elif key in ("models_dir", "keyword", "keywords_file", "stt_backend", "eureka_url", "transcribe_provider"):
            value = str(value).strip()
        elif key in ("watch_enabled", "ocr_enabled", "loopback_enabled"):
            value = bool(value)
        elif key in ("watch_interval_s", "consent_poll_interval_s", "keyword_threshold", "keyword_boost"):
            value = float(value)
        elif key in ("num_threads", "sample_rate", "channels"):
            value = int(value)
        data[key] = value
    cfg = EarsConfig.from_dict(data)
    save_config(cfg, path)
    return cfg
