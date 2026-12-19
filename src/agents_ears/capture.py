"""Audio capture surface for agents-ears.

File input is pure stdlib (``wave``). Live mic/loopback capture needs the
optional ``audio`` extra (``pyaudiowpatch`` on Windows, ``sounddevice``
elsewhere) and fails loudly with the exact install hint when missing.
"""
from __future__ import annotations

import sys
import wave
from dataclasses import dataclass
from pathlib import Path

AUDIO_EXTRA_HINT = (
    "live audio capture requires the audio extra: "
    "pip install agents-ears[audio]"
)


@dataclass
class AudioFrame:
    pcm: bytes
    sample_rate: int
    channels: int
    sample_width: int = 2

    @property
    def duration_s(self) -> float:
        frame_bytes = max(1, self.channels * self.sample_width)
        frames = len(self.pcm) / frame_bytes
        return frames / max(1, self.sample_rate)


def _probe_backend() -> tuple[str, object | None]:
    if sys.platform == "win32":
        try:
            import pyaudiowpatch  # type: ignore

            return "pyaudiowpatch", pyaudiowpatch
        except ImportError:
            pass
    try:
        import sounddevice  # type: ignore

        return "sounddevice", sounddevice
    except ImportError:
        return "unavailable", None


def audio_backend() -> str:
    return _probe_backend()[0]


def list_input_devices() -> list[dict]:
    """Probe available capture devices; empty list when no backend installed."""
    backend, module = _probe_backend()
    if module is None:
        return []
    devices: list[dict] = []
    if backend == "sounddevice":
        try:
            for index, dev in enumerate(module.query_devices()):
                if int(dev.get("max_input_channels", 0)) > 0:
                    devices.append({
                        "index": index,
                        "name": str(dev.get("name", "")),
                        "channels": int(dev.get("max_input_channels", 0)),
                        "sample_rate": float(dev.get("default_samplerate", 0)),
                        "loopback": False,
                        "backend": backend,
                    })
        except Exception:  # noqa: BLE001 - host audio stack may be absent
            return []
        return devices
    # pyaudiowpatch (Windows): input devices plus WASAPI loopback speakers
    try:
        with module.PyAudio() as pa:
            for index in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(index)
                if int(info.get("maxInputChannels", 0)) > 0:
                    devices.append({
                        "index": index,
                        "name": str(info.get("name", "")),
                        "channels": int(info.get("maxInputChannels", 0)),
                        "sample_rate": float(info.get("defaultSampleRate", 0)),
                        "loopback": False,
                        "backend": backend,
                    })
            try:
                for loop in pa.get_loopback_device_info_generator():
                    devices.append({
                        "index": int(loop.get("index", -1)),
                        "name": str(loop.get("name", "")),
                        "channels": int(loop.get("maxInputChannels", 0)),
                        "sample_rate": float(loop.get("defaultSampleRate", 0)),
                        "loopback": True,
                        "backend": backend,
                    })
            except Exception:  # noqa: BLE001 - loopback enumeration is best-effort
                pass
    except Exception:  # noqa: BLE001 - host audio stack may be absent
        return []
    return devices


def read_wav_frames(path: str | Path) -> AudioFrame:
    """Read one WAV file into an AudioFrame using only the stdlib."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"wav file not found: {target}")
    with wave.open(str(target), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    return AudioFrame(pcm=pcm, sample_rate=rate, channels=channels, sample_width=width)


class AudioCapture:
    """Live capture handle. Constructing is cheap; starting requires the extra."""

    def __init__(self, *, sample_rate: int = 16000, channels: int = 1,
                 loopback: bool = False, device_index: int | None = None) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.loopback = bool(loopback)
        self.device_index = device_index
        self._backend, self._module = _probe_backend()
        self._stream = None

    @property
    def backend(self) -> str:
        return self._backend

    def start(self, on_frame) -> None:
        """Start streaming AudioFrames into ``on_frame``. Loud without the extra."""
        if self._module is None:
            raise RuntimeError(AUDIO_EXTRA_HINT)
        if self._backend == "sounddevice":
            self._start_sounddevice(on_frame)
        else:
            self._start_pyaudiowpatch(on_frame)

    def _start_sounddevice(self, on_frame) -> None:
        sd = self._module
        frame_width = 2

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            pcm = bytes(indata)
            on_frame(AudioFrame(pcm=pcm, sample_rate=self.sample_rate,
                                channels=self.channels, sample_width=frame_width))

        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate, channels=self.channels,
            dtype="int16", device=self.device_index, callback=callback,
        )
        self._stream.start()

    def _start_pyaudiowpatch(self, on_frame) -> None:
        pa_module = self._module
        self._pa = pa_module.PyAudio()
        device_index = self.device_index
        if self.loopback and device_index is None:
            try:
                loop = next(self._pa.get_loopback_device_info_generator())
                device_index = int(loop["index"])
            except (StopIteration, KeyError) as exc:
                raise RuntimeError(
                    "no WASAPI loopback device found on this host") from exc

        def callback(in_data, frame_count, time_info, status):  # noqa: ARG001
            on_frame(AudioFrame(pcm=bytes(in_data), sample_rate=self.sample_rate,
                                channels=self.channels))
            return (None, pa_module.paContinue)

        self._stream = self._pa.open(
            format=pa_module.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            input_device_index=device_index,
            stream_callback=callback,
        )
        self._stream.start_stream()

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            if hasattr(stream, "stop"):
                stream.stop()
            elif hasattr(stream, "stop_stream"):
                stream.stop_stream()
            if hasattr(stream, "close"):
                stream.close()
        except Exception:  # noqa: BLE001 - teardown must not raise
            pass
        pa = getattr(self, "_pa", None)
        if pa is not None:
            try:
                pa.terminate()
            except Exception:  # noqa: BLE001
                pass
            self._pa = None


# ---------------------------------------------------------------------------
# Proven record-to-wav lane + in-process capture session (v0.2, klanker-bound).
#
# AudioCapture is the generic frame source; Recorder below is the measured
# loopback path from the voice-spike — it opens the WASAPI loopback at the
# device-native rate and resamples, because PortAudio won't reliably hand
# 16k mono off a 48k speaker mix.
# ---------------------------------------------------------------------------

import threading
import time
from typing import Callable, List, Optional

from .engine import SAMPLE_RATE, resample_16k, write_wav

CHUNK_S = 0.1  # 100ms blocks


def capture_available() -> bool:
    return audio_backend() != "unavailable"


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

    def __init__(self, source: str = "loopback", on_chunk: Optional[Callable] = None) -> None:
        self.source = source
        self._listeners: List[Callable] = [on_chunk] if on_chunk else []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frames: list = []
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

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        with self._lock:
            if not self._frames:
                return []
            import numpy as np

            return np.concatenate(self._frames)

    def seconds(self) -> float:
        with self._lock:
            return sum(len(f) for f in self._frames) / SAMPLE_RATE


class CaptureSession:
    """In-process capture singleton for the MCP/verb surface."""

    def __init__(self) -> None:
        self.rec: Optional[Recorder] = None
        self.started_at: float = 0.0
        self.kind: str = "loopback"
        self.on_chunk: Optional[Callable] = None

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
        if len(samples) == 0:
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
