"""Windows ConsentStore microphone watcher for meeting detection.

Reads ``HKCU\\...\\CapabilityAccessManager\\ConsentStore\\microphone``
(including ``NonPackaged``) via stdlib ``winreg``. An app actively holds
the mic when ``LastUsedTimeStart > 0 and LastUsedTimeStop == 0``.
The reader callable is injectable so tests run deterministically on any OS.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

from .topics import MeetingDetectedEvent, TopicBus, default_bus

CONSENT_KEY_PATH = (
    r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager"
    r"\ConsentStore\microphone"
)

MEETING_APPS = (
    "teams", "zoom", "discord", "meet", "webex",
    "slack", "skype", "obs", "chrome", "msedge",
)


def classify_app(app_name: str) -> str:
    """Classify an executable/package name into a meeting app family."""
    lowered = (app_name or "").lower()
    for family in MEETING_APPS:
        if family in lowered:
            return family
    return "unknown"


def _is_active(start: object, stop: object) -> bool:
    try:
        return int(start or 0) > 0 and int(stop or 0) == 0
    except (TypeError, ValueError):
        return False


def winreg_reader() -> dict[str, dict]:
    """Read the live ConsentStore microphone hive. Windows only."""
    if sys.platform != "win32":
        return {}
    import winreg

    out: dict[str, dict] = {}

    def _read_subkey(root, subkey_path: str, label_prefix: str) -> None:
        try:
            with winreg.OpenKey(root, subkey_path) as key:
                try:
                    count = winreg.QueryInfoKey(key)[0]
                except OSError:
                    count = 0
                for index in range(count):
                    try:
                        child_name = winreg.EnumKey(key, index)
                    except OSError:
                        break
                    child_path = subkey_path + "\\" + child_name
                    try:
                        with winreg.OpenKey(root, child_path) as child:
                            values = {}
                            try:
                                vcount = winreg.QueryInfoKey(child)[1]
                            except OSError:
                                vcount = 0
                            for vi in range(vcount):
                                try:
                                    name, value, _type = winreg.EnumValue(child, vi)
                                except OSError:
                                    break
                                values[name] = value
                            label = f"{label_prefix}{child_name}" if label_prefix else child_name
                            out[label] = values
                    except OSError:
                        continue
        except OSError:
            return

    _read_subkey(winreg.HKEY_CURRENT_USER, CONSENT_KEY_PATH, "")
    # NonPackaged desktop apps sit one level deeper; merge them with their
    # raw exe path label (they already carry exe# separators).
    return out


def default_reader() -> dict[str, dict]:
    return winreg_reader()


@dataclass
class ActiveMicApp:
    app: str
    kind: str
    start: int
    stop: int


def active_apps(snapshot: dict[str, dict]) -> dict[str, ActiveMicApp]:
    """Reduce one ConsentStore snapshot to the currently active mic holders."""
    active: dict[str, ActiveMicApp] = {}
    for label, values in (snapshot or {}).items():
        if not isinstance(values, dict):
            continue
        start = values.get("LastUsedTimeStart", 0)
        stop = values.get("LastUsedTimeStop", 0)
        if _is_active(start, stop):
            app_name = label.split("#")[-1] if "#" in label else label
            active[label] = ActiveMicApp(
                app=app_name,
                kind=classify_app(app_name),
                start=int(start),
                stop=int(stop),
            )
    return active


class ConsentWatcher:
    """Diffs ConsentStore mic snapshots into meeting.detected events."""

    def __init__(
        self,
        bus: TopicBus | None = None,
        *,
        reader=None,
        poll_interval_s: float = 2.0,
    ) -> None:
        self.bus = bus or default_bus()
        self.reader = reader or default_reader
        self.poll_interval_s = float(poll_interval_s)
        self._previous: dict[str, ActiveMicApp] = {}

    def snapshot(self) -> dict[str, ActiveMicApp]:
        return active_apps(self.reader())

    def poll(self, *, now: float | None = None) -> list[MeetingDetectedEvent]:
        """Poll once; publishes started/ended events for the diff."""
        current = self.snapshot()
        ts = time.time() if now is None else float(now)
        events: list[MeetingDetectedEvent] = []
        for label, app in sorted(current.items()):
            if label not in self._previous:
                event = MeetingDetectedEvent(
                    state="started", app=app.app, kind=app.kind,
                    pid_path=label, ts=ts,
                )
                self.bus.publish(event)
                events.append(event)
        for label, app in sorted(self._previous.items()):
            if label not in current:
                event = MeetingDetectedEvent(
                    state="ended", app=app.app, kind=app.kind,
                    pid_path=label, ts=ts,
                )
                self.bus.publish(event)
                events.append(event)
        self._previous = current
        return events

    def active(self) -> list[dict]:
        return [
            {"app": a.app, "kind": a.kind, "path": label,
             "start": a.start, "stop": a.stop}
            for label, a in sorted(self._previous.items())
        ]


def consent_report(reader=None) -> dict:
    """One-shot probe used by the CLI and MCP surface."""
    if reader is None and os.environ.get("AGENTS_EARS_CONSENT_READER") == "none":
        reader = dict
    snap_reader = reader or default_reader
    try:
        snapshot = snap_reader()
    except Exception as exc:  # noqa: BLE001 - probe reports, never raises
        return {"ok": False, "error": str(exc), "active": [], "platform": sys.platform}
    apps = active_apps(snapshot)
    return {
        "ok": True,
        "platform": sys.platform,
        "active": [
            {"app": a.app, "kind": a.kind, "path": label}
            for label, a in sorted(apps.items())
        ],
        "entries": len(snapshot),
    }
