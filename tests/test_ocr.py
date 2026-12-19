from __future__ import annotations

import pytest

from agents_ears.ocr import OcrHook
from agents_ears.topics import TopicBus


def test_ocr_injected_engine(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG fake")

    def engine_fn():
        return lambda path: ([[[0, 0], "Hello screen", 0.99],
                              [[0, 10], "second line", 0.9]], 0.1)

    bus = TopicBus()
    hook = OcrHook(bus=bus, engine_fn=engine_fn)
    result = hook.run(image)
    assert result.text == "Hello screen\nsecond line"
    assert result.lines == ["Hello screen", "second line"]
    assert result.boxes == 2
    events = bus.history("screen.ocr")
    assert len(events) == 1
    assert events[0]["data"]["text"] == "Hello screen\nsecond line"
    assert events[0]["data"]["boxes"] == 2


def test_ocr_missing_image():
    hook = OcrHook(engine_fn=lambda: (lambda p: []))
    with pytest.raises(FileNotFoundError):
        hook.run("nope.png")


def test_ocr_loud_without_extra(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG fake")
    hook = OcrHook()  # no injection; rapidocr absent in CI
    try:
        hook.run(image)
    except RuntimeError as exc:
        assert "pip install agents-ears[ocr]" in str(exc)
    else:
        # rapidocr installed locally: then it must actually produce a result
        pytest.skip("rapidocr-onnxruntime installed; loud-error path not reachable")
