"""CLI entry point for agents-ears."""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import __version__
from .capture import audio_backend, list_input_devices
from .config import config_file, load_config, save_config, update_config
from .consent import consent_report
from .index import TranscriptIndex
from .ocr import OcrHook
from .stt import KeywordAuthoring, SherpaSttEngine


def _print_json(payload) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_status(_args) -> int:
    from .engine import probe

    cfg = load_config()
    try:
        index = TranscriptIndex()
        counts = index.counts()
        index.close()
    except Exception as exc:  # noqa: BLE001
        counts = {"error": str(exc)}
    _print_json({
        "ok": True,
        "version": __version__,
        "config": str(config_file()),
        "audio_backend": audio_backend(),
        "stt_backend": cfg.stt_backend,
        "models_dir_configured": cfg.models_path() is not None,
        "engine": probe(cfg.models_path()),
        "keywords": cfg.keywords,
        "ocr_enabled": cfg.ocr_enabled,
        "index": counts,
    })
    return 0


def _cmd_devices(_args) -> int:
    _print_json({"backend": audio_backend(), "devices": list_input_devices()})
    return 0


def _cmd_consent(_args) -> int:
    _print_json(consent_report())
    return 0


def _authoring() -> KeywordAuthoring:
    cfg = load_config()
    return KeywordAuthoring(
        cfg.keywords,
        default_boost=cfg.keyword_boost,
        default_threshold=cfg.keyword_threshold,
    )


def _cmd_keywords(args) -> int:
    authoring = _authoring()
    action = str(args.keywords_action or "list")
    if action == "add":
        if not args.phrase:
            print("error: --phrase required", file=sys.stderr)
            return 2
        kwargs = {}
        if args.boost:
            kwargs["boost"] = args.boost
        if args.threshold:
            kwargs["threshold"] = args.threshold
        entry = authoring.add(args.phrase, **kwargs)
        cfg = load_config()
        cfg.keywords = [e.phrase for e in authoring.list()]
        save_config(cfg)
        _print_json({"ok": True, "added": entry.format_line()})
        return 0
    if action == "remove":
        removed = authoring.remove(args.phrase or "")
        if removed:
            cfg = load_config()
            cfg.keywords = [e.phrase for e in authoring.list()]
            save_config(cfg)
        _print_json({"ok": removed})
        return 0 if removed else 1
    if action == "export":
        sys.stdout.write(authoring.export_text())
        return 0
    _print_json({"keywords": [e.format_line() for e in authoring.list()]})
    return 0


def _cmd_transcribe(args) -> int:
    from pathlib import Path

    cfg = load_config()
    lane = getattr(args, "lane", "file") or "file"
    try:
        if lane == "eureka":
            from .engine import EurekaAsr

            result = {"ok": True, "lane": "eureka",
                      "text": EurekaAsr(cfg.eureka_url).transcribe_file(Path(args.wav))}
        elif lane in ("offline", "streaming"):
            from .engine import OfflineAsr, StreamingAsr, read_wav_16k

            models = cfg.models_path()
            if models is None:
                _print_json({"ok": False, "error": "no models_dir configured (agents-ears config --set models_dir=<dir>)"})
                return 1
            engine = (
                OfflineAsr(models, num_threads=cfg.num_threads)
                if lane == "offline"
                else StreamingAsr(models, num_threads=cfg.num_threads)
            )
            result = {"ok": True, "lane": lane, "text": engine.transcribe(read_wav_16k(Path(args.wav)))}
        else:
            result = SherpaSttEngine(
                model_dir=cfg.models_dir,
                keywords=_authoring(),
                sample_rate=cfg.sample_rate,
            ).transcribe_wav(args.wav)
    except Exception as exc:  # noqa: BLE001 - CLI reports loud errors as data
        _print_json({"ok": False, "error": str(exc)})
        return 1
    _print_json(result)
    return 0


def _cmd_kws_test(args) -> int:
    from pathlib import Path

    cfg = load_config()
    models, kw = cfg.models_path(), cfg.keywords_path()
    if models is None or kw is None:
        _print_json({"ok": False, "error": "no models_dir/keywords configured"})
        return 1
    try:
        from .engine import KwsEngine, read_wav_16k

        hits = KwsEngine(models, kw, num_threads=cfg.num_threads).spot(read_wav_16k(Path(args.wav)))
        _print_json({"ok": True, "hits": hits})
        return 0
    except Exception as exc:  # noqa: BLE001
        _print_json({"ok": False, "error": str(exc)})
        return 1


def _cmd_ocr(args) -> int:
    try:
        result = OcrHook().run(args.image)
    except Exception as exc:  # noqa: BLE001
        _print_json({"ok": False, "error": str(exc)})
        return 1
    _print_json({"ok": True, **result.to_dict()})
    return 0


def _cmd_search(args) -> int:
    index = TranscriptIndex()
    try:
        rows = index.search(args.query, limit=args.limit)
    finally:
        index.close()
    _print_json({"ok": True, "results": rows})
    return 0


def _cmd_capture(args) -> int:
    from pathlib import Path

    from .capture import SESSION

    action = args.action or "status"
    if action == "start":
        SESSION.start(args.source)
        _print_json({"ok": True, **SESSION.status()})
        return 0
    if action == "stop":
        out = Path(args.out) if args.out else Path.cwd() / "capture.wav"
        _print_json(SESSION.stop_to_wav(out))
        return 0
    if action == "discard":
        _print_json(SESSION.discard())
        return 0
    _print_json(SESSION.status())
    return 0


def _cmd_listen(args) -> int:
    from .listen import LISTEN

    action = args.action or "status"
    if action == "start":
        _print_json(LISTEN.start(source=args.source, vad=args.vad))
        return 0
    if action == "stop":
        _print_json(LISTEN.stop())
        return 0
    _print_json(LISTEN.status())
    return 0


def _cmd_wake(args) -> int:
    from .wake import WAKE

    action = args.action or "status"
    if action == "start":
        _print_json(WAKE.start(source=args.source))
        return 0
    if action == "stop":
        _print_json(WAKE.stop())
        return 0
    _print_json(WAKE.status())
    return 0


def _cmd_watch(args) -> int:
    from .topics import emit
    from .watch import STATE

    cfg = load_config()
    action = args.action or "status"
    if action == "start":
        STATE.start(
            cfg.meeting_allowlist,
            args.interval or cfg.watch_interval_s,
            on_event=lambda ev: emit(ev.kind, process=ev.process, since_s=ev.since_s),
        )
        _print_json({"ok": True, "running": True})
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            STATE.stop()
            _print_json({"ok": True, "stopped": True})
        return 0
    if action == "stop":
        STATE.stop()
        _print_json({"ok": True, "stopped": True})
        return 0
    _print_json({
        "running": STATE.running(),
        "events": [e.to_dict() for e in STATE.events[-20:]],
    })
    return 0


def _cmd_models(args) -> int:
    from .models import PACKS, fetch, list_packs

    cfg = load_config()
    models = cfg.models_path()
    if models is None:
        _print_json({"ok": False, "error": "no models_dir configured (agents-ears config --set models_dir=<dir>)"})
        return 1
    if args.models_action == "list":
        _print_json({"ok": True, "models_dir": str(models), "packs": list_packs(models)})
        return 0
    names = list(PACKS) if args.pack == "all" else [args.pack]
    out = {n: fetch(n, models) for n in names}
    _print_json(out)
    return 0 if all(v.get("ok") for v in out.values()) else 1


def _cmd_events(args) -> int:
    from .topics import tail

    _print_json({"topic": args.topic, "events": tail(args.topic, n=args.n)})
    return 0


def _cmd_config(args) -> int:
    if args.set:
        key, _, value = args.set.partition("=")
        if not value:
            print("error: --set expects key=value", file=sys.stderr)
            return 2
        cfg = load_config()
        current = cfg.to_dict().get(key)
        if isinstance(current, bool):
            parsed = value.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(current, int):
            parsed = int(value)
        elif isinstance(current, float):
            parsed = float(value)
        elif isinstance(current, list):
            parsed = [v.strip() for v in value.split(",") if v.strip()]
        else:
            parsed = value
        cfg = update_config(**{key: parsed})
        _print_json({"ok": True, "config": cfg.to_dict()})
        return 0
    _print_json({"path": str(config_file()), "config": load_config().to_dict()})
    return 0


def _cmd_serve(_args) -> int:
    from .mcp_server import serve

    return int(serve() or 0)


def _cmd_test(_args) -> int:
    return _cmd_status(_args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agents-ears",
        description="Ears for AI coding agents: meetings, wake words, STT, OCR, search.",
    )
    parser.add_argument("--version", action="version", version=f"agents-ears {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", help="readiness probe")
    sub.add_parser("devices", help="list audio input devices")
    sub.add_parser("consent", help="probe microphone consent state")

    kw = sub.add_parser("keywords", help="keyword authoring")
    kw.add_argument("keywords_action", nargs="?", default="list",
                    choices=["list", "add", "remove", "export"])
    kw.add_argument("--phrase", default="")
    kw.add_argument("--boost", type=float, default=0.0)
    kw.add_argument("--threshold", type=float, default=0.0)

    tr = sub.add_parser("transcribe", help="transcribe an audio file")
    tr.add_argument("wav")
    tr.add_argument("--lane", default="file",
                    choices=["file", "offline", "streaming", "eureka"],
                    help="file = stt.py batch engine; offline/streaming = sherpa packs; eureka = llb-serve --ear")

    kt = sub.add_parser("kws-test", help="KWS spotter over a wav")
    kt.add_argument("wav")

    oc = sub.add_parser("ocr", help="OCR one image")
    oc.add_argument("image")

    se = sub.add_parser("search", help="FTS5 search transcripts/OCR")
    se.add_argument("query")
    se.add_argument("--limit", type=int, default=10)

    cap = sub.add_parser("capture", help="host audio capture")
    cap.add_argument("action", nargs="?", default="status",
                     choices=["start", "stop", "discard", "status"])
    cap.add_argument("--source", default="loopback", choices=["mic", "loopback", "mix"])
    cap.add_argument("--out", default="")

    li = sub.add_parser("listen", help="live transcript lane (streaming ASR over capture)")
    li.add_argument("action", nargs="?", default="status", choices=["start", "stop", "status"])
    li.add_argument("--source", default="loopback", choices=["mic", "loopback"])
    li.add_argument("--vad", action="store_true", help="VAD-gated utterance lane")

    wk = sub.add_parser("wake", help="wake-word lane (KWS over capture)")
    wk.add_argument("action", nargs="?", default="status", choices=["start", "stop", "status"])
    wk.add_argument("--source", default="mic", choices=["mic", "loopback"])

    wt = sub.add_parser("watch", help="ConsentStore mic watcher daemon")
    wt.add_argument("action", nargs="?", default="status", choices=["start", "stop", "status"])
    wt.add_argument("--interval", type=float, default=0.0)

    md = sub.add_parser("models", help="model pack registry (list/fetch)")
    md.add_argument("models_action", nargs="?", default="list", choices=["list", "fetch"])
    md.add_argument("pack", nargs="?", default="all")

    ev = sub.add_parser("events", help="tail a topic spool")
    ev.add_argument("topic", nargs="?", default="transcript.delta")
    ev.add_argument("--n", type=int, default=50)

    cf = sub.add_parser("config", help="inspect or update ears.json")
    cf.add_argument("--set", dest="set", default="", metavar="KEY=VALUE")

    sub.add_parser("serve", help="run the FastMCP server")
    sub.add_parser("test", help="self-check (status + model probe)")
    return parser


_COMMANDS = {
    "status": _cmd_status,
    "devices": _cmd_devices,
    "consent": _cmd_consent,
    "keywords": _cmd_keywords,
    "transcribe": _cmd_transcribe,
    "kws-test": _cmd_kws_test,
    "ocr": _cmd_ocr,
    "search": _cmd_search,
    "capture": _cmd_capture,
    "listen": _cmd_listen,
    "wake": _cmd_wake,
    "watch": _cmd_watch,
    "models": _cmd_models,
    "events": _cmd_events,
    "config": _cmd_config,
    "serve": _cmd_serve,
    "test": _cmd_test,
}


def main(argv: list | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = _COMMANDS.get(args.command or "")
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
