"""CLI entry point for agents-ears."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .config import save_config
from .mcp_server import (
    ears_capture,
    ears_events,
    ears_kws_test,
    ears_listen,
    ears_status,
    ears_transcribe,
    ears_wake,
    meeting_status,
    meeting_watch,
    serve,
)

CLASSIFICATION = {
    "field": "side_effects",
    "enum": ["read-only", "mutating"],
    "boolean_field": "mutates",
    "annotation": "annotations.readOnlyHint",
    "missing": "mutating",
    "description": (
        "Read commands[name].side_effects. "
        "Missing side_effects metadata means mutating. "
        "Do not infer the class from the command name. "
        "host_local marks commands that drive this host's audio devices, "
        "microphone registry watching, or host config."
    ),
}


def _cmd(usage: str, description: str, side_effects: str, *, host_local: bool, parameters: dict | None = None) -> dict:
    read_only = side_effects == "read-only"
    spec = {
        "usage": usage,
        "description": description,
        "side_effects": side_effects,
        "mutates": not read_only,
        "annotations": {
            "readOnlyHint": read_only,
            "destructiveHint": not read_only,
            "idempotentHint": read_only,
            "openWorldHint": False,
        },
        "host_local": host_local,
    }
    if parameters:
        spec["parameters"] = parameters
    return spec


def _obj(props: dict, required: list | None = None) -> dict:
    out = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    return out


def help_json() -> dict:
    s = {"type": "string"}
    n = {"type": "integer"}
    return {
        "name": "agents-ears",
        "version": __version__,
        "cordis_expose": True,
        "description": "Local media/voice input MCP server and CLI: wake-word, STT, meeting detection, capture.",
        "classification": CLASSIFICATION,
        "commands": {
            "serve": _cmd("agents-ears serve", "Run the FastMCP server via stdio transport", "mutating", host_local=True),
            "status": _cmd("agents-ears status", "Engine/model/watcher/capture readiness", "read-only", host_local=True),
            "transcribe": _cmd(
                "agents-ears transcribe PATH [--lane offline|streaming]",
                "Transcribe a wav with the local sherpa engine",
                "mutating",
                host_local=True,
                parameters=_obj({"path": s, "lane": s}, ["path"]),
            ),
            "kws-test": _cmd(
                "agents-ears kws-test PATH",
                "Run the wake-word spotter over a wav",
                "mutating",
                host_local=True,
                parameters=_obj({"path": s}, ["path"]),
            ),
            "watch": _cmd(
                "agents-ears watch [start|stop|status]",
                "ConsentStore mic watcher (meeting detection, no capture)",
                "mutating",
                host_local=True,
            ),
            "capture": _cmd(
                "agents-ears capture [start|stop|status] [--source loopback|mic] [--out DIR]",
                "Host audio capture control",
                "mutating",
                host_local=True,
            ),
            "listen": _cmd(
                "agents-ears listen [start|stop|status] [--source loopback|mic]",
                "Live transcript lane — emits transcript.delta rows",
                "mutating",
                host_local=True,
            ),
            "wake": _cmd(
                "agents-ears wake [start|stop|status] [--source mic|loopback]",
                "Wake-word lane — emits wake.detected rows on keyword hits",
                "mutating",
                host_local=True,
            ),
            "models": _cmd(
                "agents-ears models [list|fetch] [kws|asr-streaming|asr-offline|vad|speaker|all]",
                "Model pack registry — fetch pinned sherpa-onnx assets into models_dir",
                "mutating",
                host_local=True,
            ),
            "events": _cmd(
                "agents-ears events [TOPIC] [--n N]",
                "Tail a topic spool",
                "read-only",
                host_local=True,
                parameters=_obj({"topic": s, "n": n}),
            ),
            "config": _cmd(
                "agents-ears config [--models-dir DIR] [--keyword KW] [--watch on|off]",
                "Save ears.json host config",
                "mutating",
                host_local=True,
            ),
        },
        "flags": ["--help-json"],
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agents-ears", description="Local media/voice input MCP server and CLI.")
    p.add_argument("--help-json", action="store_true", help="Emit machine-readable CLI spec as JSON.")
    sub = p.add_subparsers(dest="subcommand")
    sub.add_parser("serve", help="Run the FastMCP server via stdio transport")
    sub.add_parser("status", help="Show engine/model/watcher/capture readiness")

    t = sub.add_parser("transcribe", help="Transcribe a wav locally")
    t.add_argument("path")
    t.add_argument("--lane", choices=["offline", "streaming"], default="offline")

    k = sub.add_parser("kws-test", help="KWS spotter over a wav")
    k.add_argument("path")

    w = sub.add_parser("watch", help="ConsentStore mic watcher")
    w.add_argument("action", nargs="?", choices=["start", "stop", "status"], default="status")
    w.add_argument("--interval", type=float)

    c = sub.add_parser("capture", help="Host audio capture")
    c.add_argument("action", nargs="?", choices=["start", "stop", "status"], default="status")
    c.add_argument("--source", choices=["loopback", "mic"], default="loopback")
    c.add_argument("--out")

    li = sub.add_parser("listen", help="Live transcript lane (streaming ASR over capture)")
    li.add_argument("action", nargs="?", choices=["start", "stop", "status"], default="status")
    li.add_argument("--source", choices=["loopback", "mic"], default="loopback")
    li.add_argument("--vad", action="store_true", help="utterance lane: silero segments -> offline whisper, final rows only")

    wk = sub.add_parser("wake", help="Wake-word lane (KWS over capture)")
    wk.add_argument("action", nargs="?", choices=["start", "stop", "status"], default="status")
    wk.add_argument("--source", choices=["mic", "loopback"], default="mic")

    md = sub.add_parser("models", help="Model pack registry (list/fetch)")
    md.add_argument("action", nargs="?", choices=["list", "fetch"], default="list")
    md.add_argument("pack", nargs="?", default="all", help="pack name or 'all'")

    e = sub.add_parser("events", help="Tail a topic spool")
    e.add_argument("topic", nargs="?", default="transcript.delta")
    e.add_argument("--n", type=int, default=50)

    cf = sub.add_parser("config", help="Save ears.json host config")
    cf.add_argument("--models-dir")
    cf.add_argument("--keyword")
    cf.add_argument("--keywords-file")
    cf.add_argument("--watch", choices=["on", "off"])
    cf.add_argument("--allowlist", help="comma-separated process basenames")

    sub.add_parser("test", help="Run a self-check (status + model probe)")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    if args.help_json:
        print(json.dumps(help_json(), indent=2))
        return

    cmd = args.subcommand
    if cmd == "serve" or cmd is None:
        serve()
    elif cmd == "status":
        print(ears_status())
    elif cmd == "transcribe":
        print(ears_transcribe(args.path, lane=args.lane))
    elif cmd == "kws-test":
        print(ears_kws_test(args.path))
    elif cmd == "watch":
        if args.action == "start":
            print(meeting_watch("start", interval_s=args.interval))
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\nWatcher beendet.")
        else:
            print(meeting_watch(args.action))
    elif cmd == "capture":
        print(ears_capture(args.action, source=args.source, out=args.out))
    elif cmd == "listen":
        print(ears_listen(args.action, source=args.source, vad=args.vad))
    elif cmd == "wake":
        print(ears_wake(args.action, source=args.source))
    elif cmd == "models":
        from .config import load_config
        from .models import PACKS, fetch, list_packs

        cfg = load_config()
        models = cfg.models_path()
        if models is None:
            print(json.dumps({"ok": False, "error": "no models_dir configured (agents-ears config --models-dir <dir>)"}))
            sys.exit(1)
        if args.action == "list":
            print(json.dumps({"ok": True, "models_dir": str(models), "packs": list_packs(models)}))
        else:
            names = list(PACKS) if args.pack == "all" else [args.pack]
            out = {n: fetch(n, models) for n in names}
            print(json.dumps(out))
            if not all(v.get("ok") for v in out.values()):
                sys.exit(1)
    elif cmd == "events":
        print(ears_events(args.topic, n=args.n))
    elif cmd == "config":
        allow = args.allowlist.split(",") if args.allowlist else None
        cfg = save_config(
            models_dir=args.models_dir,
            keyword=args.keyword,
            keywords_file=args.keywords_file,
            watch_enabled=(args.watch == "on") if args.watch else None,
            meeting_allowlist=allow,
        )
        print(f"Konfiguration gespeichert: models_dir={cfg.models_dir or '-'}, keyword={cfg.keyword}, watch={cfg.watch_enabled}")
    elif cmd == "test":
        print(ears_status())
    else:
        serve()


if __name__ == "__main__":
    main()
