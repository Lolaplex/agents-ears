"""Live transcript lane — capture chunks -> streaming ASR -> transcript.delta.

Explicit opt-in (like capture): attaching transcribes what the capture
session records. Chunks feed a StreamingAsr incremental decoder; every
recognized suffix appends a ``transcript.delta`` row to the topic spool.
Speaker labels are the honest placeholder ``SPEAKER`` — speaker.diarize
does not exist yet and invented names are worse than a marker.

VAD gating is a follow-up: for now the full chunk stream feeds the
recognizer (the meeting lane starts/stops around speech anyway).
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
        self.source = "loopback"
        self.started_at = 0.0
        self.emitted = 0
        self.error: Optional[str] = None
        self._owns_capture = False

    def running(self) -> bool:
        return self._stream is not None

    def _feed(self, chunk) -> None:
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
        self.emitted += 1
        emit(
            "transcript.delta",
            source="live",
            lane="streaming",
            speaker=SPEAKER_PLACEHOLDER,
            text=delta,
            final=False,
            capture_s=round(time.time() - self.started_at, 3),
        )

    def start(self, source: str = "loopback") -> dict:
        if self.running():
            return {"ok": True, "running": True, "already": True}
        cfg = load_config()
        models = cfg.models_path()
        if models is None:
            return {"ok": False, "error": "no models_dir configured (agents-ears config --models-dir)"}
        if not capture_available():
            return {"ok": False, "error": "pyaudiowpatch not installed (agents-ears[capture])"}
        try:
            from .engine import StreamingAsr

            self._asr = StreamingAsr(models, num_threads=cfg.num_threads)
            self._stream = self._asr.new_stream()
        except Exception as e:  # noqa: BLE001
            self._asr = None
            self._stream = None
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self.source = source
        self.started_at = time.time()
        self.emitted = 0
        self.error = None
        self._owns_capture = not CAPTURE.running()
        if self._owns_capture:
            CAPTURE.start(source)
        CAPTURE.add_listener(self._feed)
        emit("capture.state", listening=True, source=source)
        return {"ok": True, "running": True, "source": source, "owns_capture": self._owns_capture}

    def stop(self) -> dict:
        if not self.running():
            return {"ok": False, "error": "no live transcript running"}
        CAPTURE.remove_listener(self._feed)
        final = ""
        try:
            final = self._stream.finish()
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        self._stream = None
        self._asr = None
        if final:
            emit(
                "transcript.delta",
                source="live",
                lane="streaming",
                speaker=SPEAKER_PLACEHOLDER,
                text=final,
                final=True,
                capture_s=round(time.time() - self.started_at, 3),
            )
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
            "owns_capture": self._owns_capture,
            "error": self.error,
        }


LISTEN = LiveTranscriber()
