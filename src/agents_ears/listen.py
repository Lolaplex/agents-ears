"""Live transcript lane — capture chunks -> streaming ASR -> transcript.delta.

Explicit opt-in (like capture): attaching transcribes what the capture
session records. Chunks feed a StreamingAsr incremental decoder; every
recognized suffix appends a ``transcript.delta`` row to the topic spool.
Speaker labels are the honest placeholder ``SPEAKER`` — speaker.diarize
does not exist yet and invented names are worse than a marker.

Two lanes: the default streams every chunk through the online zipformer
(deltas arrive continuously, silence included). ``vad=True`` gates on the
silero segmenter instead — speech is buffered into utterances, each
finished segment decodes once through the offline whisper lane, and the
delta arrives as a bounded, final row with t0/t1. Silence is never
decoded; the cost is utterance latency (~min_silence after the speaker
stops) instead of per-chunk deltas.
"""

from __future__ import annotations

import time
from typing import Optional

from .capture import SESSION as CAPTURE, capture_available
from .config import load_config
from .topics import emit

SPEAKER_PLACEHOLDER = "SPEAKER"


class LiveTranscriber:
    """Attach/detach a streaming-ASR consumer on the capture session."""

    def __init__(self) -> None:
        self._stream = None
        self._asr = None
        self._vad = None
        self._offline = None
        self.source = "loopback"
        self.started_at = 0.0
        self.emitted = 0
        self.vad = False
        self.error: Optional[str] = None
        self._owns_capture = False

    def running(self) -> bool:
        return self._stream is not None or self._vad is not None

    def _emit_delta(self, text: str, *, final: bool, lane: str, t0=None, t1=None) -> None:
        self.emitted += 1
        emit(
            "transcript.delta",
            source="live",
            lane=lane,
            speaker=SPEAKER_PLACEHOLDER,
            text=text,
            final=final,
            t0=t0,
            t1=t1,
            capture_s=round(time.time() - self.started_at, 3),
        )

    def _decode_segment(self, t0: float, t1: float, samples) -> None:
        try:
            text = self._offline.transcribe(samples)
        except Exception as e:  # noqa: BLE001 — surface the engine failure
            self.error = f"{type(e).__name__}: {e}"
            return
        if text:
            self._emit_delta(text, final=True, lane="vad+offline", t0=round(t0, 3), t1=round(t1, 3))

    def _feed(self, chunk) -> None:
        if self._vad is not None:
            try:
                self._vad.feed(chunk)
                for t0, t1, samples in self._vad.segments():
                    self._decode_segment(t0, t1, samples)
            except Exception as e:  # noqa: BLE001 — a vad hiccup must not kill capture
                self.error = f"{type(e).__name__}: {e}"
            return
        stream = self._stream
        if stream is None:
            return
        try:
            delta = stream.accept(chunk)
        except Exception as e:  # noqa: BLE001 — surface the engine failure
            self.error = f"{type(e).__name__}: {e}"
            return
        if not delta:
            return
        self._emit_delta(delta, final=False, lane="streaming")

    def start(self, source: str = "loopback", vad: bool = False) -> dict:
        if self.running():
            return {"ok": True, "running": True, "already": True}
        cfg = load_config()
        models = cfg.models_path()
        if models is None:
            return {"ok": False, "error": "no models_dir configured (agents-ears config --models-dir)"}
        if not capture_available():
            return {"ok": False, "error": "pyaudiowpatch not installed (agents-ears[capture])"}
        try:
            from .engine import EurekaAsr, OfflineAsr, StreamingAsr, Vad

            if vad:
                self._vad = Vad(models)
                if cfg.stt_backend.lower() == "eureka":
                    self._offline = EurekaAsr(cfg.eureka_url)
                else:
                    self._offline = OfflineAsr(models, num_threads=cfg.num_threads)
            else:
                self._asr = StreamingAsr(models, num_threads=cfg.num_threads)
                self._stream = self._asr.new_stream()
        except Exception as e:  # noqa: BLE001
            self._asr = None
            self._stream = None
            self._vad = None
            self._offline = None
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self.source = source
        self.started_at = time.time()
        self.emitted = 0
        self.vad = vad
        self.error = None
        self._owns_capture = not CAPTURE.running()
        if self._owns_capture:
            CAPTURE.start(source)
        CAPTURE.add_listener(self._feed)
        emit("capture.state", listening=True, source=source)
        return {"ok": True, "running": True, "source": source, "vad": vad, "owns_capture": self._owns_capture}

    def stop(self) -> dict:
        if not self.running():
            return {"ok": False, "error": "no live transcript running"}
        CAPTURE.remove_listener(self._feed)
        final = ""
        if self._vad is not None:
            try:
                self._vad.flush()
                for t0, t1, samples in self._vad.segments():
                    self._decode_segment(t0, t1, samples)
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
            self._vad = None
            self._offline = None
        else:
            try:
                final = self._stream.finish()
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
            self._stream = None
            self._asr = None
            if final:
                self._emit_delta(final, final=True, lane="streaming")
        emit("capture.state", listening=False)
        if self._owns_capture:
            # We opened the stream for listening only — close it without
            # writing a wav; recording-to-disk is ears.capture's verb.
            CAPTURE.discard()
        return {"ok": True, "emitted": self.emitted, "final": final, "error": self.error}

    def status(self) -> dict:
        return {
            "running": self.running(),
            "source": self.source,
            "started_at": self.started_at,
            "emitted": self.emitted,
            "vad": self.vad,
            "owns_capture": self._owns_capture,
            "error": self.error,
        }


LISTEN = LiveTranscriber()
