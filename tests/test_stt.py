from __future__ import annotations

import pytest

from agents_ears.stt import (
    STT_EXTRA_HINT,
    KeywordAuthoring,
    KeywordEntry,
    SherpaSttEngine,
    parse_keyword_line,
    pcm16_to_float_samples,
    validate_phrase,
)
from agents_ears.topics import TopicBus


def test_validate_phrase_normalizes():
    assert validate_phrase("  hey   klanker ") == "HEY KLANKER"


def test_validate_phrase_rejects_empty_and_reserved():
    with pytest.raises(ValueError):
        validate_phrase("   ")
    with pytest.raises(ValueError):
        validate_phrase("HEY:KLANKER")


def test_keyword_entry_validation():
    with pytest.raises(ValueError):
        KeywordEntry("X", boost=0)
    with pytest.raises(ValueError):
        KeywordEntry("X", threshold=0)
    with pytest.raises(ValueError):
        KeywordEntry("X", threshold=1.5)


def test_format_line_roundtrip():
    entry = KeywordEntry("HEY KLANKER", boost=1.5, threshold=0.25, label="wake")
    line = entry.format_line()
    assert line == "HEY KLANKER :1.5 #0.25 @wake"
    parsed = parse_keyword_line(line)
    assert parsed.phrase == "HEY KLANKER"
    assert parsed.boost == 1.5
    assert parsed.threshold == 0.25
    assert parsed.label == "wake"


def test_parse_line_defaults():
    parsed = parse_keyword_line("HEY KLANKER")
    assert parsed.boost == 1.5
    assert parsed.threshold == 0.25
    assert parsed.label == ""


def test_authoring_add_remove_list():
    authoring = KeywordAuthoring(["hey klanker"])
    assert [e.phrase for e in authoring.list()] == ["HEY KLANKER"]
    authoring.add("ok agent", boost=2.0, threshold=0.5)
    assert [e.phrase for e in authoring.list()] == ["HEY KLANKER", "OK AGENT"]
    assert authoring.remove("ok agent") is True
    assert authoring.remove("ok agent") is False
    assert [e.phrase for e in authoring.list()] == ["HEY KLANKER"]


def test_authoring_export_import_roundtrip(tmp_path):
    authoring = KeywordAuthoring(default_boost=1.5, default_threshold=0.25)
    authoring.add("HEY KLANKER")
    authoring.add("OK AGENT", boost=2.0, threshold=0.4, label="x")
    target = authoring.export_file(tmp_path / "sub" / "keywords.txt")
    text = target.read_text(encoding="utf-8")
    assert "HEY KLANKER :1.5 #0.25" in text
    loaded = KeywordAuthoring.from_file(target)
    phrases = [e.phrase for e in loaded.list()]
    assert phrases == ["HEY KLANKER", "OK AGENT"]
    entry = [e for e in loaded.list() if e.phrase == "OK AGENT"][0]
    assert entry.boost == 2.0
    assert entry.threshold == 0.4


def test_parse_text_skips_comments():
    authoring = KeywordAuthoring.parse_text("; comment\n// another\nHEY KLANKER\n")
    assert len(authoring.list()) == 1


def test_pcm16_conversion():
    import struct

    pcm = struct.pack("<hhh", 0, 16384, -16384)
    samples = pcm16_to_float_samples(pcm)
    assert samples[0] == 0.0
    assert samples[1] == pytest.approx(0.5)
    assert samples[2] == pytest.approx(-0.5)
    assert pcm16_to_float_samples(b"") == []


class _FakeResult:
    def __init__(self, text):
        self.text = text


class _FakeStream:
    def __init__(self):
        self.samples = None
        self.result = _FakeResult("hallo welt")

    def accept_waveform(self, rate, samples):
        self.samples = (rate, samples)


class _FakeRecognizer:
    def __init__(self):
        self.stream = _FakeStream()

    def create_stream(self):
        return self.stream

    def decode_stream(self, stream):
        pass


def test_transcribe_wav_with_injected_recognizer(tone_wav):
    path, pcm = tone_wav
    bus = TopicBus()
    engine = SherpaSttEngine(bus=bus, recognizer_fn=lambda self: _FakeRecognizer())
    result = engine.transcribe_wav(path)
    assert result["ok"] is True
    assert result["text"] == "hallo welt"
    states = [r["data"]["state"] for r in bus.history("voice.state")]
    assert states == ["transcribing", "idle"]
    deltas = bus.history("transcript.delta")
    assert len(deltas) == 1
    assert deltas[0]["data"]["text"] == "hallo welt"
    assert deltas[0]["data"]["final"] is True


def test_transcribe_pcm16_callable_recognizer(tone_wav):
    _path, pcm = tone_wav
    engine = SherpaSttEngine(
        recognizer_fn=lambda self: (lambda samples, rate: "callable result"))
    result = engine.transcribe_pcm16(pcm, 16000)
    assert result["text"] == "callable result"


def test_transcribe_loud_without_extra_or_model_dir():
    engine = SherpaSttEngine()  # no injection, no sherpa-onnx in CI, no model dir
    try:
        engine.transcribe_pcm16(b"\x00\x00" * 100, 16000)
    except RuntimeError as exc:
        # either the missing extra hint or the missing model dir config error —
        # both are loud, actionable failures; never a silent stub.
        assert "pip install" in str(exc) or "stt_model_dir" in str(exc)
    else:
        raise AssertionError("expected RuntimeError without stt extra/model dir")


class _FakeKwsStream:
    def __init__(self):
        self.result = "HEY KLANKER"

    def accept_waveform(self, rate, samples):
        pass


class _FakeKws:
    def __init__(self):
        self._decoded = False

    def create_stream(self):
        return _FakeKwsStream()

    def is_ready(self, stream):
        if self._decoded:
            return False
        self._decoded = True
        return True

    def decode_stream(self, stream):
        pass


def test_keyword_spotting_injected(tone_wav):
    _path, pcm = tone_wav
    bus = TopicBus()
    engine = SherpaSttEngine(bus=bus, kws_fn=lambda self: _FakeKws())
    detected = engine.spot_keywords_pcm16(pcm, 16000)
    assert detected == ["HEY KLANKER"]
    states = [r["data"]["state"] for r in bus.history("voice.state")]
    assert "listening" in states
    assert "wake" in states
