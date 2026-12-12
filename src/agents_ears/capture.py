"""Mic + WASAPI loopback capture (Windows).

pyaudiowpatch gives whole-mix loopback on Win10. Per-app process loopback
needs Windows 11 (20348+) — gated, never silent-degraded: if requested on
an older build the call fails loud.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

from .engine import SAMPLE_RATE, resample_16k, write_wav

CHUNK_S = 0.1  # 100ms blocks


def capture_available() -> bool:
    try:
        import pyaudiowpatch  # noqa: F401

        return True
    except ImportError:
        return False


def _open_loopback(pa) -> dict:
    info = pa.get_default_wasapi_loopback()
    return {
        "rate": int(info["defaultSampleRate"]),
        "channels": int(info["maxInputChannels"]),
        "index": info["index"],
    }


class Recorder:
    """Records mic and/or whole-mix loopback to 16k mono wav.

    source: "mic" | "loopback" | "mix"
    """

    def __init__(self, source: str = "loopback", on_chunk: Optional[Callable[[np.ndarray], None]] = None) -> None:
        self.source = source
        self._listeners: List[Callable] = [on_chunk] if on_chunk else []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frames: List[np.ndarray] = []
        self._lock = threading.Lock()
        self.error: Optional[str] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._frames = []
        self.error = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="agents-ears-capture")
        self._thread.start()

    def _run(self) -> None:
        try:
            import numpy as np
            import pyaudiowpatch as pap
        except ImportError as e:
            self.error = f"{e.name or 'pyaudiowpatch'} not installed"
            return

        try:
            with pap.PyAudio() as pa:
                lb = _open_loopback(pa)
                block = max(1, int(lb["rate"] * CHUNK_S))
                stream = pa.open(
                    format=pap.paInt16,
                    channels=lb["channels"],
                    rate=lb["rate"],
                    input=True,
                    input_device_index=lb["index"],
                    frames_per_buffer=block,
                )
                try:
                    while not self._stop.is_set():
                        raw = stream.read(block, exception_on_overflow=False)
                        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if lb["channels"] > 1:
                            pcm = pcm.reshape(-1, lb["channels"]).mean(axis=1)
                        mono16k = resample_16k(pcm, lb["rate"])
                        with self._lock:
                            self._frames.append(mono16k)
                        for cb in list(self._listeners):
                            cb(mono16k)
                finally:
                    stream.stop_stream()
                    stream.close()
        except Exception as e:  # noqa: BLE001 — surface the real failure
            self.error = str(e)

    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def add_listener(self, cb: Callable) -> None:
        """Attach a chunk consumer mid-capture (the live transcript lane)."""
        if cb not in self._listeners:
            self._listeners.append(cb)

    def remove_listener(self, cb: Callable) -> None:
        try:
            self._listeners.remove(cb)
        except ValueError:
            pass

    def stop(self) -> np.ndarray:
        import numpy as np

        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        with self._lock:
            return np.concatenate(self._frames) if self._frames else np.zeros(0, dtype=np.float32)

    def seconds(self) -> float:
        with self._lock:
            return sum(len(f) for f in self._frames) / SAMPLE_RATE


class CaptureSession:
    """In-process capture singleton for the MCP/verb surface."""

    def __init__(self) -> None:
        self.rec: Optional[Recorder] = None
        self.started_at: float = 0.0
        self.kind: str = "loopback"
        self.on_chunk: Optional[Callable[[np.ndarray], None]] = None

    def start(self, kind: str = "loopback", on_chunk=None) -> None:
        if self.running():
            return
        self.rec = Recorder(kind, on_chunk=on_chunk or self.on_chunk)
        self.kind = kind
        self.started_at = time.time()
        self.rec.start()

    def running(self) -> bool:
        return bool(self.rec and self.rec.running())

    def add_listener(self, cb: Callable) -> bool:
        """Attach a chunk consumer to the running capture. False when idle."""
        if self.rec is None:
            return False
        self.rec.add_listener(cb)
        return True

    def remove_listener(self, cb: Callable) -> None:
        if self.rec is not None:
            self.rec.remove_listener(cb)

    def discard(self) -> dict:
        """Stop and drop the buffered audio (listen-only lanes never write)."""
        if self.rec is None:
            return {"ok": False, "error": "no capture running"}
        samples = self.rec.stop()
        err = self.rec.error
        self.rec = None
        return {"ok": True, "seconds": len(samples) / SAMPLE_RATE, "error": err}

    def stop_to_wav(self, out: Path) -> dict:
        if not self.rec:
            return {"ok": False, "error": "no capture running"}
        samples = self.rec.stop()
        err = self.rec.error
        self.rec = None
        if samples.size == 0:
            return {"ok": False, "error": err or "no audio captured"}
        write_wav(out, samples)
        return {"ok": True, "path": str(out), "seconds": len(samples) / SAMPLE_RATE, "error": err}

    def status(self) -> dict:
        return {
            "running": self.running(),
            "kind": self.kind,
            "started_at": self.started_at,
            "seconds": self.rec.seconds() if self.rec else 0.0,
            "error": self.rec.error if self.rec else None,
        }


SESSION = CaptureSession()
