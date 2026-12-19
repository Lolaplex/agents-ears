"""CLI entry point for agents-ears."""
from __future__ import annotations

import argparse
import json
import sys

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
        "stt_model_dir_configured": bool(cfg.stt_model_dir),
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
    cfg = load_config()
    engine = SherpaSttEngine(
        model_dir=cfg.stt_model_dir,
        keywords=_authoring(),
        sample_rate=cfg.sample_rate,
    )
    try:
        result = engine.transcribe_wav(args.wav)
    except Exception as exc:  # noqa: BLE001 - CLI reports loud errors as data
        _print_json({"ok": False, "error": str(exc)})
        return 1
    _print_json(result)
    return 0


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

    tr = sub.add_parser("transcribe", help="transcribe a WAV file")
    tr.add_argument("wav")

    oc = sub.add_parser("ocr", help="OCR one image")
    oc.add_argument("image")

    se = sub.add_parser("search", help="FTS5 search transcripts/OCR")
    se.add_argument("query")
    se.add_argument("--limit", type=int, default=10)

    cf = sub.add_parser("config", help="inspect or update ears.json")
    cf.add_argument("--set", dest="set", default="", metavar="KEY=VALUE")

    sub.add_parser("serve", help="run the FastMCP server")
    return parser


_COMMANDS = {
    "status": _cmd_status,
    "devices": _cmd_devices,
    "consent": _cmd_consent,
    "keywords": _cmd_keywords,
    "transcribe": _cmd_transcribe,
    "ocr": _cmd_ocr,
    "search": _cmd_search,
    "config": _cmd_config,
    "serve": _cmd_serve,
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
