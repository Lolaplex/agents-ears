"""Wake-word lane — capture chunks -> KWS spotter -> wake.detected rows.

Explicit like capture/listen: starting attaches a KWS consumer to the
capture session (mic by default — the wake lane hears the human, not the
mix). Chunks queue into a worker thread running the sherpa KeywordSpotter;
a hit appends a ``wake.detected`` row to the topic spool and lands in
``hits``. Spotting is detection only — what happens on a hit (route a
turn, start listening) is the caller's decision.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import List, Optional

from .capture import SESSION as CAPTURE, capture_available
from .config import load_config
from .topics import emit


class WakeListener:
    """Attach/detach a keyword-spotter consumer on the capture session."""

    def __init__(self) -> None:
        self._q: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None
        self.hits: List[str] = []
        self.source = "mic"
        self.started_at = 0.0
        self.error: Optional[str] = None
        self._owns_capture = False

    def running(self) -> bool:
        return self._q is not None

    def _chunk_iter(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            yield item

    def _on_hit(self, keyword: str) -> None:
        self.hits.append(keyword)
        emit("wake.detected", keyword=keyword)

    def _run(self, kws) -> None:
        try:
            kws.spot_chunks(self._chunk_iter(), on_hit=self._on_hit)
        except Exception as e:  # noqa: BLE001 — surface the engine failure
            self.error = f"{type(e).__name__}: {e}"

    def start(self, source: str = "mic") -> dict:
        if self.running():
            return {"ok": True, "running": True, "already": True}
        cfg = load_config()
        models = cfg.models_path()
        kw = cfg.keywords_path()
        if models is None or kw is None:
            return {"ok": False, "error": "no models_dir/keywords configured (agents-ears config --models-dir <dir>)"}
        if not capture_available():
            return {"ok": False, "error": "pyaudiowpatch not installed (agents-ears[capture])"}
        try:
            from .engine import KwsEngine

            kws = KwsEngine(models, kw, num_threads=cfg.num_threads)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self._q = queue.Queue()
        self.hits = []
        self.error = None
        self.source = source
        self.started_at = time.time()
        self._owns_capture = not CAPTURE.running()
        if self._owns_capture:
            CAPTURE.start(source)
        CAPTURE.add_listener(self._q.put)
        self._thread = threading.Thread(
            target=self._run, args=(kws,), daemon=True, name="agents-ears-wake"
        )
        self._thread.start()
        emit("voice.state", wake=True, source=source)
        return {"ok": True, "running": True, "source": source, "keyword": cfg.keyword, "owns_capture": self._owns_capture}

    def stop(self) -> dict:
        if not self.running():
            return {"ok": False, "error": "no wake listener running"}
        CAPTURE.remove_listener(self._q.put)
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None
        self._q = None
        if self._owns_capture:
            CAPTURE.discard()
        emit("voice.state", wake=False)
        return {"ok": True, "hits": list(self.hits), "error": self.error}

    def status(self) -> dict:
        return {
            "running": self.running(),
            "source": self.source,
            "started_at": self.started_at,
            "hits": list(self.hits),
            "owns_capture": self._owns_capture,
            "error": self.error,
        }


WAKE = WakeListener()
