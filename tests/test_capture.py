from __future__ import annotations

import pytest

from agents_ears.capture import (
    AUDIO_EXTRA_HINT,
    AudioCapture,
    list_input_devices,
    read_wav_frames,
)


def test_read_wav_frames_stdlib(tone_wav):
    path, pcm = tone_wav
    frame = read_wav_frames(path)
    assert frame.sample_rate == 16000
    assert frame.channels == 1
    assert frame.sample_width == 2
    assert frame.pcm == pcm
    assert 0.4 < frame.duration_s < 0.6


def test_read_wav_missing():
    with pytest.raises(FileNotFoundError):
        read_wav_frames("does-not-exist.wav")


def test_list_input_devices_never_raises():
    devices = list_input_devices()
    assert isinstance(devices, list)


def test_capture_start_loud_without_backend(monkeypatch):
    capture = AudioCapture()
    capture._backend = "unavailable"
    capture._module = None
    with pytest.raises(RuntimeError, match="agents-ears\\[audio\\]"):
        capture.start(lambda frame: None)


def test_capture_stop_idempotent():
    capture = AudioCapture()
    capture.stop()  # never started: must not raise
    capture.stop()


def test_audio_extra_hint_is_actionable():
    assert "pip install" in AUDIO_EXTRA_HINT
