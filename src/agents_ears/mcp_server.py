"""FastMCP server for agents-ears.

Exposes the ears plane — status, devices, consent probe, keyword
authoring, transcription, OCR, and transcript search — over the
zero-dependency ``agents_workspace.mcpserve`` shim (FastMCP fallback).
"""
from __future__ import annotations

import json
import sys

try:
    from agents_workspace.mcpserve import MCPServer as FastMCP
except ImportError:  # pragma: no cover - legacy fallback
    from mcp.server.fastmcp import FastMCP

from . import __version__
from .capture import audio_backend, list_input_devices
from .config import load_config
from .consent import consent_report
from .index import TranscriptIndex
from .ocr import OcrHook
from .stt import KeywordAuthoring, SherpaSttEngine
from .topics import TopicBus

mcp = FastMCP("agents-ears")

_bus = TopicBus()


def _engine() -> SherpaSttEngine:
    cfg = load_config()
    keywords = KeywordAuthoring(
        cfg.keywords,
        default_boost=cfg.keyword_boost,
        default_threshold=cfg.keyword_threshold,
    )
    return SherpaSttEngine(
        model_dir=cfg.stt_model_dir,
        keywords=keywords,
        sample_rate=cfg.sample_rate,
        bus=_bus,
    )


@mcp.tool()
def ears_status() -> str:
    """Report agents-ears readiness: version, audio backend, STT/OCR config."""
    cfg = load_config()
    try:
        index = TranscriptIndex()
        counts = index.counts()
        index.close()
    except Exception as exc:  # noqa: BLE001 - status reports, never raises
        counts = {"error": str(exc)}
    return json.dumps({
        "ok": True,
        "version": __version__,
        "platform": sys.platform,
        "audio_backend": audio_backend(),
        "stt_backend": cfg.stt_backend,
        "stt_model_dir_configured": bool(cfg.stt_model_dir),
        "keywords": cfg.keywords,
        "ocr_enabled": cfg.ocr_enabled,
        "loopback_enabled": cfg.loopback_enabled,
        "index": counts,
    }, sort_keys=True)


@mcp.tool()
def ears_list_devices() -> str:
    """List audio input/loopback capture devices (empty when no audio extra)."""
    return json.dumps({
        "backend": audio_backend(),
        "devices": list_input_devices(),
    })


@mcp.tool()
def ears_consent_check() -> str:
    """Probe which applications currently hold the microphone (Windows)."""
    return json.dumps(consent_report())


@mcp.tool()
def ears_keywords(action: str = "list", phrase: str = "",
                  boost: float = 0.0, threshold: float = 0.0) -> str:
    """List/add/remove wake-word keywords in the active authoring set.

    Args:
        action: 'list', 'add', or 'remove'.
        phrase: keyword phrase for add/remove (e.g. 'HEY KLANKER').
        boost: optional sherpa boost override (>0 enables).
        threshold: optional sherpa threshold override (>0 enables).
    """
    cfg = load_config()
    authoring = KeywordAuthoring(
        cfg.keywords,
        default_boost=cfg.keyword_boost,
        default_threshold=cfg.keyword_threshold,
    )
    op = str(action or "list").strip().lower()
    if op == "add":
        if not phrase.strip():
            return json.dumps({"ok": False, "error": "phrase required"})
        kwargs = {}
        if boost:
            kwargs["boost"] = boost
        if threshold:
            kwargs["threshold"] = threshold
        entry = authoring.add(phrase, **kwargs)
        from .config import save_config

        cfg.keywords = [e.phrase for e in authoring.list()]
        save_config(cfg)
        return json.dumps({"ok": True, "added": entry.format_line()})
    if op == "remove":
        removed = authoring.remove(phrase)
        if removed:
            from .config import save_config

            cfg.keywords = [e.phrase for e in authoring.list()]
            save_config(cfg)
        return json.dumps({"ok": removed})
    return json.dumps({
        "ok": True,
        "keywords": [e.format_line() for e in authoring.list()],
        "export": authoring.export_text(),
    })


@mcp.tool()
def ears_transcribe(wav_path: str) -> str:
    """Transcribe one WAV file with the configured sherpa-onnx backend.

    Args:
        wav_path: path to a PCM WAV file.
    """
    try:
        result = _engine().transcribe_wav(wav_path)
    except Exception as exc:  # noqa: BLE001 - tool surface reports errors as data
        return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps(result)


@mcp.tool()
def ears_ocr(image_path: str) -> str:
    """Run OCR over one screenshot/image and return detected text lines.

    Args:
        image_path: path to a PNG/JPEG image.
    """
    try:
        result = OcrHook(bus=_bus).run(image_path)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps({"ok": True, **result.to_dict()})


@mcp.tool()
def ears_search(query: str, limit: int = 10) -> str:
    """Full-text search over indexed transcripts and OCR frames.

    Args:
        query: FTS5 query text (e.g. 'deployment' or 'error AND timeout').
        limit: maximum rows (default 10).
    """
    try:
        index = TranscriptIndex()
        rows = index.search(query, limit=int(limit or 10))
        index.close()
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps({"ok": True, "results": rows})


def serve() -> int:
    return mcp.run()
