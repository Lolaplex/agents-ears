"""File-to-text transcription across providers, one public function.

Provider choice: explicit ``provider`` argument wins, then
``config.transcribe_provider``, then automatic — first ready of eureka
(configured url), groq (key), openai (key), local (faster-whisper
installed). Keys resolve from the environment first, then the host
secret vault via agents-workspace. Provider error text surfaces verbatim
in TranscribeFailed — never a key.
"""

from __future__ import annotations

import importlib.util
import json
import mimetypes
import os
import uuid
from pathlib import Path

from .config import EarsConfig, load_config

PROVIDERS = ("eureka", "groq", "openai", "local")

_ENDPOINTS = {
    "groq": ("https://api.groq.com/openai/v1/audio/transcriptions", "whisper-large-v3-turbo", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1/audio/transcriptions", "whisper-1", "OPENAI_API_KEY"),
}

_ALIASES = {"faster-whisper": "local", "local-whisper": "local"}


class TranscribeUnavailable(RuntimeError):
    """Transcription is not set up; the message says what is missing."""


class TranscribeFailed(RuntimeError):
    """The provider failed or returned no text; the message holds the
    provider's own error text, never a key."""


def _canonical(name: str) -> str:
    name = (name or "").strip().lower()
    return _ALIASES.get(name, name)


def _secret(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if value:
        return value
    try:
        import agents_workspace

        return (agents_workspace.resolve_secret(name, scope="host") or "").strip()
    except ImportError:
        return ""
    except Exception:
        return ""


def _multipart(fields: dict, file_field: str, file_path: Path) -> tuple:
    boundary = f"----ears{uuid.uuid4().hex}"
    parts: list = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    mime = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    parts.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
            f"filename=\"{file_path.name}\"\r\nContent-Type: {mime}\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(file_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), boundary


def _upstream_error_detail(exc: Exception) -> str:
    """Concise upstream error body without credentials or request noise."""
    import urllib.error

    if isinstance(exc, urllib.error.HTTPError):
        try:
            raw = exc.read().decode("utf-8", errors="replace")[:1000]
        except Exception:
            raw = ""
        detail = raw.strip()
        try:
            data = json.loads(raw) if raw else {}
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("code") or detail)
            elif isinstance(err, str):
                detail = err
        except (ValueError, TypeError):
            pass
        return f"HTTP {exc.code}: {detail or exc.reason}"
    return " ".join(str(exc).split()) or exc.__class__.__name__


def _post_transcription(url: str, api_key: str, model: str, path: Path) -> str:
    """Shared groq/openai multipart POST — urllib only, 120 s timeout."""
    import urllib.request

    body, boundary = _multipart({"model": model, "response_format": "json"}, "file", path)
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read() or b"{}")
    except Exception as exc:
        detail = _upstream_error_detail(exc)
        # The upstream body sometimes echoes the request; a key never leaks.
        detail = detail.replace(api_key, "***")
        raise TranscribeFailed(detail) from exc
    return str(data.get("text") or "").strip()


def _ready(provider: str, config: EarsConfig) -> bool:
    if provider == "eureka":
        return bool((config.eureka_url or "").strip())
    if provider in _ENDPOINTS:
        return bool(_secret(_ENDPOINTS[provider][2]))
    if provider == "local":
        return importlib.util.find_spec("faster_whisper") is not None
    return False


def _pick(config: EarsConfig) -> str:
    for provider in PROVIDERS:
        if _ready(provider, config):
            return provider
    raise TranscribeUnavailable(
        "no transcription provider ready: set eureka_url in ears.json, "
        "GROQ_API_KEY or OPENAI_API_KEY in the environment or host vault, "
        "or pip install faster-whisper for the local lane"
    )


def status(config: EarsConfig | None = None) -> dict:
    """Readiness probe — no network."""
    cfg = config or load_config()
    named = _canonical(cfg.transcribe_provider)
    if named:
        if named not in PROVIDERS:
            return {"ready": False, "provider": "", "reason": f"unknown transcribe_provider: {named}"}
        if _ready(named, cfg):
            return {"ready": True, "provider": named, "reason": ""}
        return {"ready": False, "provider": named, "reason": _missing_reason(named)}
    try:
        provider = _pick(cfg)
    except TranscribeUnavailable as exc:
        return {"ready": False, "provider": "", "reason": str(exc)}
    return {"ready": True, "provider": provider, "reason": ""}


def _missing_reason(provider: str) -> str:
    if provider == "eureka":
        return "eureka_url not configured (agents-ears config --set eureka_url <llb-serve --ear url>)"
    if provider in _ENDPOINTS:
        return f"{_ENDPOINTS[provider][2]} missing in environment and host secret vault"
    return "faster-whisper not installed (pip install faster-whisper)"


def transcribe(
    path: str | Path,
    *,
    provider: str = "",
    model: str = "",
    config: EarsConfig | None = None,
) -> dict:
    """Transcribe one audio file to text. Returns {"text", "provider", "model"}."""
    cfg = config or load_config()
    target = Path(path)
    if not target.is_file():
        raise TranscribeFailed(f"audio file is missing: {target}")

    name = _canonical(provider) or _canonical(cfg.transcribe_provider)
    if name:
        if name not in PROVIDERS:
            raise TranscribeUnavailable(f"unknown transcription provider: {name}")
        if not _ready(name, cfg):
            raise TranscribeUnavailable(f"provider {name} not ready: {_missing_reason(name)}")
    else:
        name = _pick(cfg)

    if name == "eureka":
        from .engine import EurekaAsr

        try:
            text = EurekaAsr(cfg.eureka_url).transcribe_file(target)
        except Exception as exc:
            raise TranscribeFailed(" ".join(str(exc).split()) or exc.__class__.__name__) from exc
        used_model = model or "eureka"
    elif name in _ENDPOINTS:
        url, default_model, key_name = _ENDPOINTS[name]
        key = _secret(key_name)
        if not key:
            raise TranscribeUnavailable(f"provider {name} not ready: {_missing_reason(name)}")
        used_model = model or default_model
        text = _post_transcription(url, key, used_model, target)
    else:
        if importlib.util.find_spec("faster_whisper") is None:
            raise TranscribeUnavailable("provider local not ready: " + _missing_reason("local"))
        from faster_whisper import WhisperModel

        used_model = model or "small"
        try:
            whisper = WhisperModel(used_model, device="cpu", compute_type="int8")
            segments, _info = whisper.transcribe(str(target))
            text = " ".join(str(seg.text).strip() for seg in segments).strip()
        except Exception as exc:
            raise TranscribeFailed(" ".join(str(exc).split()) or exc.__class__.__name__) from exc

    if not text:
        raise TranscribeFailed(f"provider {name} returned no transcript text")
    return {"text": text, "provider": name, "model": used_model}
