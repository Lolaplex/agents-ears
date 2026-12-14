"""FastMCP server for agents-ears — local voice/media input for coding agents."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

try:
    # Zero-dep stdlib shim (preferred when agents-workspace>=0.3 is present).
    from agents_workspace.mcpserve import MCPServer as FastMCP
except ImportError:  # pragma: no cover - legacy fallback
    from mcp.server.fastmcp import FastMCP

from . import __version__
from .capture import SESSION as CAPTURE, capture_available
from .config import load_config
from .engine import EurekaAsr, OfflineAsr, StreamingAsr, KwsEngine, probe, read_wav_16k
from .listen import LISTEN
from .topics import emit, tail
from .wake import WAKE
from .watch import STATE as WATCH, meeting_holders

mcp = FastMCP("agents-ears")


def _status() -> dict:
    cfg = load_config()
    models = cfg.models_path()
    caps = probe(models)
    caps.update(
        version=__version__,
        keyword=cfg.keyword,
        stt_backend=cfg.stt_backend,
        eureka_configured=bool(cfg.eureka_url.strip()),
        watch_enabled=cfg.watch_enabled,
        watch_running=WATCH.running(),
        capture=CAPTURE.status(),
        listen=LISTEN.status(),
        wake=WAKE.status(),
        meetings_now=[],
    )
    if WATCH.running():
        try:
            caps["meetings_now"] = meeting_holders(cfg.meeting_allowlist)
        except Exception:
            pass
    return caps


@mcp.tool()
def ears_status() -> str:
    """Report ears engine, model, watcher and capture readiness — booleans and paths, never secrets."""
    return json.dumps(_status(), indent=2)


@mcp.tool()
def ears_transcribe(path: str, lane: str = "offline") -> str:
    """Transcribe a wav file locally. lane: 'offline' (batch) or 'streaming'.

    The batch lane follows the configured stt_backend — 'sherpa' (local
    whisper pack) or 'eureka' (llb-serve --ear, Qwen3-ASR). The streaming
    lane is sherpa-only.

    Args:
        path: wav file path (absolute or under the current working directory).
        lane: 'offline' (default, batch) or 'streaming' (zipformer online recognizer).
    """
    cfg = load_config()
    wav = Path(path).expanduser()
    if not wav.is_file():
        return f"Fehler: Datei nicht gefunden: {wav}"
    eureka_lane = lane != "streaming" and cfg.stt_backend.lower() == "eureka"
    models = cfg.models_path()
    if models is None and not eureka_lane:
        return "Fehler: kein models_dir konfiguriert (agents-ears config --models-dir <dir>)."
    try:
        samples = read_wav_16k(wav)
        if lane == "streaming":
            text = StreamingAsr(models, num_threads=cfg.num_threads).transcribe(samples)
        elif eureka_lane:
            text = EurekaAsr(cfg.eureka_url).transcribe(samples)
        else:
            text = OfflineAsr(models, num_threads=cfg.num_threads).transcribe(samples)
        emit("transcript.delta", source="batch", path=str(wav), text=text, final=True)
        return text or "(kein Text erkannt)"
    except Exception as e:  # noqa: BLE001 — surface the real engine failure
        return f"Fehler bei Transkription: {e}"


@mcp.tool()
def ears_kws_test(path: str) -> str:
    """Run the wake-word spotter over a wav file and report hits.

    Args:
        path: wav file path to test against the configured keywords.
    """
    cfg = load_config()
    models = cfg.models_path()
    kw = cfg.keywords_path()
    if models is None or kw is None:
        return "Fehler: kein models_dir/keywords konfiguriert."
    wav = Path(path).expanduser()
    if not wav.is_file():
        return f"Fehler: Datei nicht gefunden: {wav}"
    try:
        hits = KwsEngine(models, kw, num_threads=cfg.num_threads).spot(read_wav_16k(wav))
        return json.dumps({"keyword": cfg.keyword, "hits": hits})
    except Exception as e:  # noqa: BLE001
        return f"Fehler beim KWS-Test: {e}"


@mcp.tool()
def meeting_status() -> str:
    """Meeting detection state: watcher on/off, mic-holding allowlisted processes right now, recent events."""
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
    return json.dumps(out, indent=2)


@mcp.tool()
def meeting_watch(action: str = "start", interval_s: Optional[float] = None) -> str:
    """Start or stop the ConsentStore mic watcher. Emits meeting.detected/meeting.ended topics — detection only, never captures audio.

    Args:
        action: 'start' | 'stop' | 'status'.
        interval_s: poll interval override (seconds).
    """
    cfg = load_config()

    def on_event(ev):
        emit(ev.kind, process=ev.process, since_s=ev.since_s)

    if action == "start":
        WATCH.start(cfg.meeting_allowlist, interval_s or cfg.watch_interval_s, on_event=on_event)
        emit("voice.state", watch=True)
        return "Watcher läuft."
    if action == "stop":
        WATCH.stop()
        emit("voice.state", watch=False)
        return "Watcher gestoppt."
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
            return "Fehler: pyaudiowpatch nicht installiert (agents-ears[capture])."
        if CAPTURE.running():
            return "Aufnahme läuft bereits."
        CAPTURE.start(source)
        emit("capture.state", running=True, source=source)
        return f"Aufnahme gestartet ({source})."
    if action == "stop":
        target = Path(out).expanduser() if out else Path.cwd() / "captures" / f"capture-{int(time.time())}.wav"
        if target.suffix.lower() != ".wav":
            target = target / f"capture-{int(time.time())}.wav"
        res = CAPTURE.stop_to_wav(target)
        emit("capture.state", running=False, **{k: v for k, v in res.items() if k != "ok"})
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
    if action == "start":
        return json.dumps(WAKE.start(source))
    if action == "stop":
        return json.dumps(WAKE.stop())
    return json.dumps(WAKE.status())


@mcp.tool()
def ears_events(topic: str = "transcript.delta", n: int = 50) -> str:
    """Tail a topic spool: transcript.delta, meeting.detected, meeting.ended, voice.state, capture.state.

    Args:
        topic: topic name.
        n: max rows (newest last).
    """
    return json.dumps(tail(topic, n=n), indent=2)


def serve() -> None:
    """Runs the FastMCP server via stdio transport; starts the watcher if enabled."""
    cfg = load_config()
    if cfg.watch_enabled:
        def on_event(ev):
            emit(ev.kind, process=ev.process, since_s=ev.since_s)

        WATCH.start(cfg.meeting_allowlist, cfg.watch_interval_s, on_event=on_event)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    serve()
