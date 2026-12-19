"""FastMCP server for agents-ears.

Exposes the ears plane over the zero-dependency
``agents_workspace.mcpserve`` shim (FastMCP fallback): readiness,
devices, consent probe, keyword authoring, STT lanes (file batch /
streaming / offline / eureka --ear), OCR, transcript search, capture,
live listen, wake-word, meeting watch, and the topic spool.

Every event flows through ``default_bus()`` — the same bus whose spool
the kernel tails — so tool-emitted rows reach ``meeting.events`` and
transcript consumers regardless of which process produced them.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

try:
    from agents_workspace.mcpserve import MCPServer as FastMCP
except ImportError:  # pragma: no cover - legacy fallback
    from mcp.server.fastmcp import FastMCP

from . import __version__
from .capture import SESSION as CAPTURE, audio_backend, capture_available, list_input_devices
from .config import load_config
from .consent import consent_report
from .index import TranscriptIndex
from .ocr import OcrHook
from .stt import KeywordAuthoring, SherpaSttEngine
from .topics import default_bus, emit, tail

mcp = FastMCP("agents-ears")

_bus = default_bus()


def _engine() -> SherpaSttEngine:
    cfg = load_config()
    keywords = KeywordAuthoring(
        cfg.keywords,
        default_boost=cfg.keyword_boost,
        default_threshold=cfg.keyword_threshold,
    )
    return SherpaSttEngine(
        model_dir=cfg.models_dir,
        keywords=keywords,
        sample_rate=cfg.sample_rate,
        bus=_bus,
    )


@mcp.tool()
def ears_status() -> str:
    """Report agents-ears readiness: engine/model probes, audio backend, watcher/capture/listen/wake state, index counts."""
    from .engine import probe
    from .listen import LISTEN
    from .wake import WAKE
    from .watch import STATE as WATCH

    cfg = load_config()
    models = cfg.models_path()
    caps = probe(models)
    try:
        index = TranscriptIndex()
        counts = index.counts()
        index.close()
    except Exception as exc:  # noqa: BLE001 - status reports, never raises
        counts = {"error": str(exc)}
    caps.update(
        ok=True,
        version=__version__,
        platform=sys.platform,
        audio_backend=audio_backend(),
        stt_backend=cfg.stt_backend,
        eureka_configured=bool(cfg.eureka_url.strip()),
        keyword=cfg.keyword,
        keywords=cfg.keywords,
        ocr_enabled=cfg.ocr_enabled,
        loopback_enabled=cfg.loopback_enabled,
        watch_enabled=cfg.watch_enabled,
        watch_running=WATCH.running(),
        capture=CAPTURE.status(),
        listen=LISTEN.status(),
        wake=WAKE.status(),
        index=counts,
    )
    return json.dumps(caps, sort_keys=True)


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
def ears_transcribe(wav_path: str, lane: str = "file") -> str:
    """Transcribe an audio file. lane: 'file' (default, keyword-aware batch engine), 'offline' (sherpa whisper), 'streaming' (zipformer), 'eureka' (llb-serve --ear, Qwen3-ASR — accepts non-wav uploads).

    Args:
        wav_path: path to the audio file.
        lane: decode lane (see above).
    """
    cfg = load_config()
    wav = Path(wav_path).expanduser()
    if not wav.is_file():
        return json.dumps({"ok": False, "error": f"file not found: {wav}"})
    # An unspecified batch lane follows the configured stt_backend —
    # 'eureka' routes to llb-serve --ear instead of the local file engine.
    if lane == "file" and cfg.stt_backend.lower() == "eureka":
        lane = "eureka"
    try:
        if lane == "eureka":
            from .engine import EurekaAsr

            result = {"ok": True, "lane": lane,
                      "text": EurekaAsr(cfg.eureka_url).transcribe_file(wav)}
        elif lane in ("offline", "streaming"):
            from .engine import OfflineAsr, StreamingAsr, read_wav_16k

            models = cfg.models_path()
            if models is None:
                return json.dumps({"ok": False, "error": "no models_dir configured (agents-ears config --set models_dir=<dir>)"})
            engine = (
                OfflineAsr(models, num_threads=cfg.num_threads)
                if lane == "offline"
                else StreamingAsr(models, num_threads=cfg.num_threads)
            )
            result = {"ok": True, "lane": lane,
                      "text": engine.transcribe(read_wav_16k(wav))}
            emit("transcript.delta", source="batch", lane=lane,
                 text=result["text"], final=True)
        else:
            result = _engine().transcribe_wav(str(wav))
    except Exception as exc:  # noqa: BLE001 - tool surface reports errors as data
        return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps(result)


@mcp.tool()
def ears_kws_test(path: str) -> str:
    """Run the wake-word spotter over a wav file and report hits.

    Args:
        path: wav file path to test against the configured keywords.
    """
    from .engine import KwsEngine, read_wav_16k

    cfg = load_config()
    models, kw = cfg.models_path(), cfg.keywords_path()
    if models is None or kw is None:
        return json.dumps({"ok": False, "error": "no models_dir/keywords configured"})
    wav = Path(path).expanduser()
    if not wav.is_file():
        return json.dumps({"ok": False, "error": f"file not found: {wav}"})
    try:
        hits = KwsEngine(models, kw, num_threads=cfg.num_threads).spot(read_wav_16k(wav))
        return json.dumps({"ok": True, "keyword": cfg.keyword, "hits": hits})
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)})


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


@mcp.tool()
def meeting_status() -> str:
    """Meeting detection state: watcher on/off, mic-holding allowlisted processes right now, recent events."""
    from .watch import STATE as WATCH, meeting_holders

    cfg = load_config()
    out = {
        "watch_running": WATCH.running(),
        "watch_enabled_config": cfg.watch_enabled,
        "allowlist": cfg.meeting_allowlist,
        "active": [],
        "recent_events": [e.to_dict() for e in WATCH.events[-20:]],
    }
    try:
        out["active"] = meeting_holders(cfg.meeting_allowlist)
    except Exception:
        pass
    return json.dumps(out)


@mcp.tool()
def meeting_watch(action: str = "start", interval_s: Optional[float] = None) -> str:
    """Start or stop the ConsentStore mic watcher. Emits meeting.detected/meeting.ended topics — detection only, never captures audio.

    Args:
        action: 'start' | 'stop' | 'status'.
        interval_s: poll interval override (seconds).
    """
    from .watch import STATE as WATCH

    cfg = load_config()

    def on_event(ev):
        emit(ev.kind, process=ev.process, since_s=ev.since_s)

    if action == "start":
        WATCH.start(cfg.meeting_allowlist, interval_s or cfg.watch_interval_s, on_event=on_event)
        emit("voice.state", watch=True)
        return json.dumps({"ok": True, "running": True})
    if action == "stop":
        WATCH.stop()
        emit("voice.state", watch=False)
        return json.dumps({"ok": True, "stopped": True})
    return meeting_status()


@mcp.tool()
def ears_capture(action: str = "status", source: str = "loopback", out: Optional[str] = None) -> str:
    """Host audio capture control: start mic/loopback recording, stop and write wav into a directory.

    Args:
        action: 'start' | 'stop' | 'status'.
        source: 'loopback' (whole-mix, works on Win10) or 'mic'.
        out: directory or wav path for 'stop' output; defaults to <cwd>/captures/<ts>.wav.
    """
    if action == "start":
        if not capture_available():
            return json.dumps({"ok": False, "error": "audio backend unavailable (agents-ears[audio])"})
        if CAPTURE.running():
            return json.dumps({"ok": False, "error": "capture already running"})
        CAPTURE.start(source)
        emit("capture.state", listening=True, source=source)
        return json.dumps({"ok": True, "running": True, "source": source})
    if action == "stop":
        target = Path(out).expanduser() if out else Path.cwd() / "captures" / f"capture-{int(time.time())}.wav"
        if target.suffix.lower() != ".wav":
            target = target / f"capture-{int(time.time())}.wav"
        res = CAPTURE.stop_to_wav(target)
        emit("capture.state", listening=False, **{k: v for k, v in res.items() if k != "ok"})
        return json.dumps(res)
    return json.dumps(CAPTURE.status())


@mcp.tool()
def ears_listen(action: str = "status", source: str = "loopback", vad: bool = False) -> str:
    """Live transcript lane: attach an ASR consumer to the capture session — emits transcript.delta rows while running.

    Args:
        action: 'start' | 'stop' | 'status'.
        source: 'loopback' (whole-mix, works on Win10) or 'mic' — used when listen starts the capture itself.
        vad: gate on silero segments — utterance-bounded final rows decoded by the offline whisper lane instead of continuous streaming deltas.
    """
    from .listen import LISTEN

    if action == "start":
        return json.dumps(LISTEN.start(source, vad=vad))
    if action == "stop":
        return json.dumps(LISTEN.stop())
    return json.dumps(LISTEN.status())


@mcp.tool()
def ears_wake(action: str = "status", source: str = "mic") -> str:
    """Wake-word lane: attach a sherpa KeywordSpotter to the capture session (mic by default) — emits wake.detected rows on hits.

    Args:
        action: 'start' | 'stop' | 'status'.
        source: 'mic' (default — the wake lane hears the human) or 'loopback'.
    """
    from .wake import WAKE

    if action == "start":
        return json.dumps(WAKE.start(source))
    if action == "stop":
        return json.dumps(WAKE.stop())
    return json.dumps(WAKE.status())


@mcp.tool()
def ears_events(topic: str = "transcript.delta", n: int = 50) -> str:
    """Tail a topic spool: transcript.delta, meeting.detected, voice.state, capture.state, screen.ocr.

    Args:
        topic: topic name.
        n: max rows (newest last).
    """
    return json.dumps(tail(topic, n=n))


def serve() -> int:
    """Run the FastMCP server via stdio transport; starts the watcher if enabled."""
    cfg = load_config()
    if cfg.watch_enabled:
        from .watch import STATE as WATCH

        def on_event(ev):
            emit(ev.kind, process=ev.process, since_s=ev.since_s)

        WATCH.start(cfg.meeting_allowlist, cfg.watch_interval_s, on_event=on_event)
    return int(mcp.run(transport="stdio") or 0)


if __name__ == "__main__":
    serve()
