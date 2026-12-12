"""agents-ears unit tests — listener plumbing, live-transcript emission, honest errors.

Run with any python: `python tests/test_listen.py` (unittest, stdlib-only —
no engine needed; the sherpa lanes are e2e-proven, not mocked here).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ.setdefault("AGENTS_EARS_TOPICS", tempfile.mkdtemp(prefix="ears-topics-"))
os.environ.setdefault("AGENTS_EARS_CONFIG", str(Path(tempfile.mkdtemp(prefix="ears-cfg-")) / "ears.json"))

from agents_ears.capture import SESSION as CAPTURE, Recorder  # noqa: E402
from agents_ears.listen import LISTEN, LiveTranscriber, SPEAKER_PLACEHOLDER  # noqa: E402
from agents_ears.topics import tail  # noqa: E402


class _FakeStream:
    """Incremental-ASR double — returns a delta once, then silence."""

    def __init__(self):
        self.calls = 0

    def accept(self, _chunk):
        self.calls += 1
        return "hello meeting" if self.calls == 1 else ""

    def finish(self):
        return "final words"


class TestListenerPlumbing(unittest.TestCase):
    def test_add_remove_listener_on_recorder(self):
        rec = Recorder("loopback")
        seen = []
        cb = seen.append
        rec.add_listener(cb)
        self.assertIn(cb, rec._listeners)
        rec.remove_listener(cb)
        self.assertNotIn(cb, rec._listeners)
        rec.remove_listener(cb)  # idempotent

    def test_capture_session_listener_requires_running(self):
        CAPTURE.rec = None
        self.assertFalse(CAPTURE.add_listener(lambda c: None))
        CAPTURE.rec = Recorder("loopback")
        try:
            cb = lambda c: None  # noqa: E731
            self.assertTrue(CAPTURE.add_listener(cb))
            CAPTURE.remove_listener(cb)
            self.assertEqual(CAPTURE.rec._listeners, [])
        finally:
            CAPTURE.rec = None

    def test_discard_stops_without_wav(self, *_):
        rec = Recorder("loopback")
        CAPTURE.rec = rec
        out = CAPTURE.discard()
        self.assertTrue(out["ok"])
        self.assertIsNone(CAPTURE.rec)


class TestLiveTranscriber(unittest.TestCase):
    def setUp(self):
        self.lt = LiveTranscriber()

    def test_delta_rows_carry_speaker_placeholder(self):
        self.lt._stream = _FakeStream()
        self.lt._feed(b"chunk")
        rows = tail("transcript.delta", n=10)
        self.assertTrue(rows, "no delta emitted")
        row = rows[-1]
        self.assertEqual(row["text"], "hello meeting")
        self.assertEqual(row["speaker"], SPEAKER_PLACEHOLDER)
        self.assertFalse(row["final"])
        self.assertEqual(row["lane"], "streaming")

    def test_stream_error_surfaces_not_crashes(self):
        class Boom:
            def accept(self, _c):
                raise RuntimeError("decoder blew up")

            def finish(self):
                return ""

        self.lt._stream = Boom()
        self.lt._feed(b"chunk")
        self.assertIn("decoder blew up", self.lt.error)

    def test_start_without_models_is_honest_error(self):
        out = self.lt.start()
        self.assertFalse(out["ok"])
        self.assertIn("models_dir", out["error"])
        self.assertFalse(self.lt.running())

    def test_stop_without_stream_is_honest_error(self):
        out = self.lt.stop()
        self.assertFalse(out["ok"])

    def test_finish_emits_final_row(self):
        lt = LiveTranscriber()
        lt._stream = _FakeStream()
        lt._owns_capture = False
        out = lt.stop()
        self.assertTrue(out["ok"])
        self.assertEqual(out["final"], "final words")
        rows = [r for r in tail("transcript.delta", n=10) if r.get("final")]
        self.assertTrue(rows)
        self.assertEqual(rows[-1]["speaker"], SPEAKER_PLACEHOLDER)


class _FakeVad:
    """Segmenter double — pops one utterance on first feed."""

    def __init__(self):
        self.flushed = False
        self._queued = True

    def feed(self, _chunk):
        pass

    def segments(self):
        if self._queued:
            self._queued = False
            yield (1.25, 3.5, b"seg-samples")

    def flush(self):
        self.flushed = True


class _FakeOffline:
    def transcribe(self, samples):
        assert samples == b"seg-samples"
        return "bounded utterance"


class TestVadLane(unittest.TestCase):
    def test_segment_decode_emits_bounded_delta(self):
        lt = LiveTranscriber()
        lt._vad = _FakeVad()
        lt._offline = _FakeOffline()
        lt._feed(b"chunk")
        rows = [r for r in tail("transcript.delta", n=10) if r.get("lane") == "vad+offline"]
        self.assertTrue(rows, "no vad-lane delta emitted")
        row = rows[-1]
        self.assertEqual(row["text"], "bounded utterance")
        self.assertTrue(row["final"])
        self.assertEqual(row["t0"], 1.25)
        self.assertEqual(row["t1"], 3.5)
        self.assertEqual(row["speaker"], SPEAKER_PLACEHOLDER)

    def test_vad_running_and_stop_flushes(self):
        lt = LiveTranscriber()
        vad = _FakeVad()
        lt._vad = vad
        lt._offline = _FakeOffline()
        lt._owns_capture = False
        self.assertTrue(lt.running())
        out = lt.stop()
        self.assertTrue(out["ok"])
        self.assertTrue(vad.flushed)
        self.assertFalse(lt.running())


class TestSingletons(unittest.TestCase):
    def test_module_singletons_exist(self):
        self.assertIsInstance(LISTEN, LiveTranscriber)
        self.assertIn("running", LISTEN.status())


if __name__ == "__main__":
    unittest.main(verbosity=2)
