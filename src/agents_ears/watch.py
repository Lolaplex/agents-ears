"""ConsentStore mic watcher — meeting detection on Windows.

Signal: HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\
CapabilityAccessManager\\ConsentStore\\microphone\\<app> —
LastUsedTimeStop == 0 while a binary holds the mic. Survives in-app
mute, unlike window titles. Process allowlist decides whether a holder
counts as a "meeting" (Teams/Zoom/Slack/Discord/…).

Two app shapes: packaged apps are direct subkeys; Win32 binaries live
one level deeper under ``NonPackaged`` keyed by the full exe path
(``C:#dir#bin#app.exe``) — the allowlist matches the leaf basename.

Legacy note: the pre-1809 ``DeviceAccess\\Global\\{GUID}\\ConsentStore``
hive still exists on-disk but stays empty on measured Windows builds —
CapabilityAccessManager is the live one (probed on this box 2026-12-12:
real Discord mic-holds visible under NonPackaged).

Emits meeting.detected / meeting.ended events. No capture happens here —
detection only; recording is the caller's explicit decision.
"""

from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

try:
    import winreg
except ImportError:  # ConsentStore is Windows-only; probes report honestly
    winreg = None  # type: ignore[assignment]

_MIC_HIVE_PATH = (
    r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
)


def _filetime_to_seconds(ft: int) -> float:
    # 100-ns intervals since 1601-01-01 → unix seconds
    return (ft - 116444736000000000) / 10_000_000


# ---------------------------------------------------------------------------
# registry change notification — the fast path
#
# RegNotifyChangeKeyValue on the microphone hive fires when Windows writes a
# consent entry (start/stop timestamps land when frames begin/end flowing).
# That is the ms-latency detection path; the poll interval stays as a
# backstop because notifications can be dropped under load.

_REG_NOTIFY_FLAGS = 0x00000001 | 0x00000004 | 0x00000002  # NAME | LAST_SET | ATTRIBUTES
_WAIT_OBJECT_0 = 0


def _open_hive_handle():
    """A live PyHKEY on the mic hive, or None when the hive is absent."""
    if winreg is None:
        return None
    try:
        return winreg.OpenKey(winreg.HKEY_CURRENT_USER, _MIC_HIVE_PATH)
    except OSError:
        return None


class _NotifyHandle:
    """Arms RegNotifyChangeKeyValue; wait() returns True on a change."""

    def __init__(self, hkey) -> None:
        self._hkey = hkey
        self._event = ctypes.windll.kernel32.CreateEventW(None, False, False, None)

    def arm(self) -> None:
        ctypes.windll.advapi32.RegNotifyChangeKeyValue(
            int(self._hkey), True, _REG_NOTIFY_FLAGS, self._event, True
        )

    def wait(self, ms: int) -> bool:
        rc = ctypes.windll.kernel32.WaitForSingleObject(self._event, ms)
        return rc == _WAIT_OBJECT_0

    def close(self) -> None:
        try:
            ctypes.windll.kernel32.CloseHandle(self._event)
        except Exception:
            pass
        try:
            self._hkey.Close()
        except Exception:
            pass


def _holders_under(root, prefix: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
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
                    out.append({
                        "app": prefix + sub,
                        "since_s": _filetime_to_seconds(int(start)),
                    })
        except OSError:
            continue
    return out


def mic_holders() -> List[Dict[str, object]]:
    """Apps currently holding the mic (LastUsedTimeStop == 0).

    Packaged apps sit directly under the microphone hive; Win32 binaries
    nest under ``NonPackaged`` — both shapes are scanned.
    """
    if winreg is None:
        return []
    holders: List[Dict[str, object]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _MIC_HIVE_PATH) as root:
            holders.extend(_holders_under(root, ""))
            try:
                with winreg.OpenKey(root, "NonPackaged") as np:
                    holders.extend(_holders_under(np, "NonPackaged#"))
            except OSError:
                pass
    except OSError:
        pass
    return holders


def _np_exe_path(app: str) -> Optional[str]:
    """Registry NonPackaged key name -> real exe path, when resolvable.

    ``NonPackaged#C:#dir#bin#app.exe`` -> ``C:\\dir\\bin\\app.exe``.
    Packaged-app keys return None (no image path to liveness-check).
    """
    if not app.startswith("NonPackaged#"):
        return None
    raw = app[len("NonPackaged#"):]
    if len(raw) < 4 or raw[1] != ":":
        return None
    return raw[:2] + "\\" + raw[3:].replace("#", "\\")


def _running_image_paths() -> set:
    """Lowercase full image paths of running processes (psapi, stdlib ctypes)."""
    paths: set = set()
    try:
        psapi = ctypes.windll.psapi
        kernel32 = ctypes.windll.kernel32
    except AttributeError:
        return paths
    arr = (ctypes.c_ulong * 4096)()
    needed = ctypes.c_ulong()
    if not psapi.EnumProcesses(arr, ctypes.sizeof(arr), ctypes.byref(needed)):
        return paths
    n = min(needed.value // ctypes.sizeof(ctypes.c_ulong), len(arr))
    buf = ctypes.create_unicode_buffer(1024)
    for pid in list(arr[:n]):
        if pid == 0:
            continue
        h = kernel32.OpenProcess(0x0410, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            continue
        try:
            size = ctypes.c_ulong(1024)
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                paths.add(buf.value.lower())
        finally:
            kernel32.CloseHandle(h)
    return paths


def meeting_holders(allowlist: List[str]) -> List[Dict[str, object]]:
    """Mic holders whose leaf name matches the meeting allowlist.

    ``LastUsedTimeStop == 0`` can also mean "crashed/killed while holding"
    — a dead process is never reported. NonPackaged entries get an
    ``alive`` flag from a real process scan; dead ones are excluded (a
    phantom hold must not fire meeting.detected forever).
    """
    allow = {a.lower() for a in allowlist}
    running = _running_image_paths()
    out = []
    for h in mic_holders():
        leaf = str(h["app"]).split("#")[-1].split("\\")[-1].lower()
        if leaf not in allow:
            continue
        exe = _np_exe_path(str(h["app"]))
        if exe is not None:
            h["alive"] = exe.lower() in running
            if not h["alive"]:
                continue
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
        notify = None
        hkey = _open_hive_handle()
        if hkey is not None:
            try:
                notify = _NotifyHandle(hkey)
            except Exception:
                notify = None
        try:
            if notify is None:
                while not self._stop.is_set():
                    self._tick()
                    self._stop.wait(self._interval)
                return
            # Fast path: a consent write signals the event -> immediate diff.
            # Backstop: the poll interval still ticks in case a notification
            # was dropped. Each async registration fires once — re-arm after
            # every signaled wait, never while a registration is pending.
            self._tick()
            deadline = time.time() + self._interval
            notify.arm()
            while not self._stop.is_set():
                wait_ms = min(500, max(1, int((deadline - time.time()) * 1000)))
                changed = notify.wait(wait_ms)
                if changed:
                    self._tick()
                    deadline = time.time() + self._interval
                    notify.arm()
                elif time.time() >= deadline:
                    self._tick()
                    deadline = time.time() + self._interval
        finally:
            if notify is not None:
                notify.close()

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
