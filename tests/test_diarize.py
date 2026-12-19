"""Diarize-lane tests — windowing + clustering seams (engine-free).

The sherpa path is e2e-proven (voice-spike two_speakers.wav ->
SPEAKER_1/2 alternating); these pin the pure seams.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ.setdefault("AGENTS_EARS_TOPICS", tempfile.mkdtemp(prefix="ears-topics-"))
os.environ.setdefault("AGENTS_EARS_CONFIG", str(Path(tempfile.mkdtemp(prefix="ears-cfg-")) / "ears.json"))

from agents_ears.diarize import _cluster, _windows, diarize_wav  # noqa: E402


class TestWindows(unittest.TestCase):
    def test_splits_long_segment(self):
        seg = [0.0] * 16000 * 5  # 5s
        out = list(_windows(1.0, 6.0, seg, window_s=2.0, min_s=0.7))
        self.assertEqual([(r[0], r[1]) for r in out], [(1.0, 3.0), (3.0, 5.0), (5.0, 6.0)])

    def test_drops_short_tail(self):
        seg = [0.0] * int(16000 * 4.5)
        out = list(_windows(0.0, 4.5, seg, window_s=4.0, min_s=0.7))
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0][0], out[0][1]), (0.0, 4.0))


class TestCluster(unittest.TestCase):
    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed (agents-ears[stt])")

    def test_two_clusters_alternating(self):
        import numpy as np

        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        labels, sims = _cluster([a, b, a.copy(), b.copy()], threshold=0.65)
        self.assertEqual(labels, [0, 1, 0, 1])
        self.assertIsNone(sims[0])
        self.assertIsNone(sims[1])
        self.assertAlmostEqual(sims[2], 1.0)

    def test_far_embeddings_split(self):
        import numpy as np

        labels, _ = _cluster(
            [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])],
            threshold=0.65,
        )
        self.assertEqual(sorted(set(labels)), [0, 1, 2])


class TestDiarizeHonestErrors(unittest.TestCase):
    def test_missing_config(self):
        out = diarize_wav(Path("nope.wav"))
        self.assertFalse(out["ok"])
        self.assertIn("models_dir", out["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
