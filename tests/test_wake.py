"""Wake-lane tests — hit emission, queue lifecycle, honest errors.

Engine-free like test_listen: the sherpa path is e2e-proven
(voice-spike/out/e2e_wake.py), not mocked here.
"""

from __future__ import annotations

import os
import queue
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ.setdefault("AGENTS_EARS_TOPICS", tempfile.mkdtemp(prefix="ears-topics-"))
os.environ.setdefault("AGENTS_EARS_CONFIG", str(Path(tempfile.mkdtemp(prefix="ears-cfg-")) / "ears.json"))

from agents_ears.topics import tail  # noqa: E402
from agents_ears.wake import WAKE, WakeListener  # noqa: E402


class TestWakeLane(unittest.TestCase):
    def setUp(self):
        self.wl = WakeListener()

    def test_stop_without_running_is_honest_error(self):
        out = self.wl.stop()
        self.assertFalse(out["ok"])
        self.assertIn("no wake listener", out["error"])

    def test_start_without_config_is_honest_error(self):
        out = self.wl.start()
        self.assertFalse(out["ok"])
        self.assertIn("models_dir/keywords", out["error"])
        self.assertFalse(self.wl.running())

    def test_on_hit_emits_wake_detected(self):
        self.wl._on_hit("HEY KLANKER")
        self.assertEqual(self.wl.hits, ["HEY KLANKER"])
        rows = [r for r in tail("wake.detected", n=10) if r.get("topic") == "wake.detected"]
        self.assertTrue(rows, "no wake.detected row emitted")
        self.assertEqual(rows[-1]["keyword"], "HEY KLANKER")

    def test_chunk_iter_stops_on_sentinel(self):
        self.wl._q = queue.Queue()
        self.wl._q.put(b"a")
        self.wl._q.put(b"b")
        self.wl._q.put(None)
        self.wl._q.put(b"never")
        self.assertEqual(list(self.wl._chunk_iter()), [b"a", b"b"])

    def test_status_shape(self):
        st = self.wl.status()
        for key in ("running", "source", "started_at", "hits", "owns_capture", "error"):
            self.assertIn(key, st)
        self.assertFalse(st["running"])


class TestWakeSingleton(unittest.TestCase):
    def test_singleton(self):
        self.assertIsInstance(WAKE, WakeListener)
        self.assertIn("running", WAKE.status())


if __name__ == "__main__":
    unittest.main(verbosity=2)
