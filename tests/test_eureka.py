"""agents-ears unit tests — eureka --ear ASR lane (backend pick + wire shape).

Run with any python: `python tests/test_eureka.py` (unittest, stdlib-only —
the HTTP surface is faked; a live llb-serve --ear is e2e territory).
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ.setdefault("AGENTS_EARS_TOPICS", tempfile.mkdtemp(prefix="ears-topics-"))
os.environ.setdefault("AGENTS_EARS_CONFIG", str(Path(tempfile.mkdtemp(prefix="ears-cfg-")) / "ears.json"))

try:
    import numpy as np  # noqa: E402
except ImportError:  # numpy is an [stt] extra — wire-shape tests skip without it
    np = None  # noqa: E402

from agents_ears import mcp_server  # noqa: E402
from agents_ears.config import update_config  # noqa: E402
from agents_ears.engine import EurekaAsr  # noqa: E402


class _FakeResp:
    def __init__(self, payload: dict):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class TestEurekaAsr(unittest.TestCase):
    def test_unconfigured_url_is_honest_error(self):
        with self.assertRaises(FileNotFoundError):
            EurekaAsr("")

    def _require_np(self):
        if np is None:
            self.skipTest("numpy not installed (agents-ears[stt])")

    def test_transcribe_posts_wav_multipart_and_returns_text(self):
        self._require_np()
        captured = {}

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["ctype"] = req.headers["Content-type"]
            captured["body"] = req.data
            return _FakeResp({"text": "hello eureka"})

        with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
            text = EurekaAsr("http://127.0.0.1:8787/").transcribe(np.zeros(1600, dtype=np.float32))
        self.assertEqual(text, "hello eureka")
        self.assertEqual(captured["url"], "http://127.0.0.1:8787/v1/audio/transcriptions")
        self.assertIn("multipart/form-data", captured["ctype"])
        # multipart carries a real wav (RIFF header in the file part)
        self.assertIn(b"RIFF", captured["body"])

    def test_reply_without_text_is_loud(self):
        self._require_np()
        with mock.patch.object(urllib.request, "urlopen", lambda req, timeout=0: _FakeResp({"error": "no ear"})):
            with self.assertRaises(RuntimeError):
                EurekaAsr("http://h:1").transcribe(np.zeros(1600, dtype=np.float32))


class TestBackendPick(unittest.TestCase):
    def setUp(self):
        self._wav = Path(tempfile.mktemp(prefix="ears-eureka-", suffix=".wav"))
        import wave

        with wave.open(str(self._wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 1600)

    def tearDown(self):
        self._wav.unlink(missing_ok=True)

    def test_eureka_backend_skips_models_dir_requirement(self):
        update_config(stt_backend="eureka", eureka_url="http://h:1", models_dir="")
        with mock.patch.object(
            urllib.request, "urlopen", lambda req, timeout=0: _FakeResp({"text": "via eureka"})
        ):
            out = json.loads(mcp_server.ears_transcribe(str(self._wav)))
        self.assertEqual(out["text"], "via eureka")

    def test_sherpa_backend_still_requires_models_dir(self):
        update_config(stt_backend="sherpa-onnx", models_dir="")
        out = json.loads(mcp_server.ears_transcribe(str(self._wav), lane="offline"))
        self.assertIn("models_dir", out["error"])

    def test_streaming_lane_stays_sherpa_under_eureka_backend(self):
        update_config(stt_backend="eureka", eureka_url="http://h:1", models_dir="")
        out = json.loads(mcp_server.ears_transcribe(str(self._wav), lane="streaming"))
        # streaming lane is sherpa-only → models_dir error, never the eureka URL
        self.assertIn("models_dir", out["error"])


if __name__ == "__main__":
    unittest.main()
