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
