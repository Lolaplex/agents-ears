"""ConsentStore mic watcher — meeting detection on Windows.

Signal: HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\
DeviceAccess\\Global\\{...mic...}\\ConsentStore\\microphone\\<app> —
LastUsedTimeStop == 0 while a binary holds the mic. Survives in-app
mute, unlike window titles. Process allowlist decides whether a holder
counts as a "meeting" (Teams/Zoom/Slack/Discord/…).

Emits meeting.detected / meeting.ended events. No capture happens here —
detection only; recording is the caller's explicit decision.
"""

from __future__ import annotations

import threading
import time
import winreg
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

_MIC_HIVE = (
    winreg.HKEY_CURRENT_USER,
    r"Software\Microsoft\Windows\CurrentVersion\DeviceAccess\Global"
    r"\{2EEF81BE-33FA-4800-9670-1CD474972C3F}\ConsentStore\microphone",
)


def _filetime_to_seconds(ft: int) -> float:
    # 100-ns intervals since 1601-01-01 → unix seconds
    return (ft - 116444736000000000) / 10_000_000


def mic_holders() -> List[Dict[str, object]]:
    """Apps currently holding the mic (LastUsedTimeStop == 0)."""
    holders: List[Dict[str, object]] = []
    try:
        with winreg.OpenKey(_MIC_HIVE[0], _MIC_HIVE[1]) as root:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, idx)
                except OSError:
                    break
                idx += 1
                try:
                    with winreg.OpenKey(root, sub) as k:
                        stop, _ = winreg.QueryValueEx(k, "LastUsedTimeStop")
                        start = winreg.QueryValueEx(k, "LastUsedTimeStart")[0]
                        if int(stop) == 0:
                            holders.append({
                                "app": sub,
                                "since_s": _filetime_to_seconds(int(start)),
                            })
                except OSError:
                    continue
    except OSError:
        pass
    return holders


def meeting_holders(allowlist: List[str]) -> List[Dict[str, object]]:
    """Mic holders whose leaf name matches the meeting allowlist."""
    allow = {a.lower() for a in allowlist}
    out = []
    for h in mic_holders():
        leaf = str(h["app"]).split("#")[-1].split("\\")[-1].lower()
        if leaf in allow:
            h["process"] = leaf
            out.append(h)
    return out


@dataclass
class WatchEvent:
    kind: str  # "meeting.detected" | "meeting.ended"
    process: str
    ts: float
    since_s: float = 0.0

    def to_dict(self) -> dict:
        return {"kind": self.kind, "process": self.process, "ts": self.ts, "since_s": self.since_s}


class MicWatcher:
    """Polls ConsentStore on an interval; fires callbacks on transitions."""

    def __init__(
        self,
        allowlist: List[str],
        interval_s: float = 2.0,
        on_event: Optional[Callable[[WatchEvent], None]] = None,
    ) -> None:
        self._allowlist = allowlist
        self._interval = interval_s
        self._on_event = on_event
        self._active: Dict[str, Dict[str, object]] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def snapshot(self) -> List[Dict[str, object]]:
        return meeting_holders(self._allowlist)

    def _tick(self) -> None:
        current = {str(h["app"]): h for h in self.snapshot()}
        for app, h in current.items():
            if app not in self._active:
                ev = WatchEvent("meeting.detected", str(h.get("process", app)), time.time(), float(h.get("since_s", 0)))
                self._emit(ev)
        for app, h in self._active.items():
            if app not in current:
                ev = WatchEvent("meeting.ended", str(h.get("process", app)), time.time())
                self._emit(ev)
        self._active = current

    def _emit(self, ev: WatchEvent) -> None:
        if self._on_event:
            try:
                self._on_event(ev)
            except Exception:
                pass

    def run_forever(self) -> None:
        self._active = {}
        while not self._stop.is_set():
            self._tick()
            self._stop.wait(self._interval)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self.run_forever, daemon=True, name="agents-ears-micwatch")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


@dataclass
class WatchState:
    """In-process watcher singleton for the MCP/verb surface."""

    watcher: Optional[MicWatcher] = None
    events: List[WatchEvent] = field(default_factory=list)
    max_events: int = 200

    def record(self, ev: WatchEvent) -> None:
        self.events.append(ev)
        del self.events[: max(0, len(self.events) - self.max_events)]

    def start(self, allowlist: List[str], interval_s: float, on_event=None) -> None:
        def emit(ev: WatchEvent) -> None:
            self.record(ev)
            if on_event:
                on_event(ev)

        if self.watcher is None:
            self.watcher = MicWatcher(allowlist, interval_s, on_event=emit)
        else:
            self.watcher._allowlist = allowlist
            self.watcher._interval = interval_s
            self.watcher._on_event = emit
        self.watcher.start()

    def stop(self) -> None:
        if self.watcher:
            self.watcher.stop()

    def running(self) -> bool:
        return bool(self.watcher and self.watcher._thread and self.watcher._thread.is_alive())


STATE = WatchState()
