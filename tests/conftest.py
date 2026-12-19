from __future__ import annotations

import math
import struct
import wave

import pytest


@pytest.fixture(autouse=True)
def isolated_host(tmp_path, monkeypatch):
    """Every test runs against a throwaway host dir and config/index files."""
    host = tmp_path / "host"
    monkeypatch.setenv("AGENTS_HOST_DIR", str(host))
    monkeypatch.setenv("AGENTS_EARS_CONFIG", str(tmp_path / "ears.json"))
    monkeypatch.setenv("AGENTS_EARS_INDEX", str(tmp_path / "ears_index.db"))
    monkeypatch.delenv("AGENTS_EARS_EVENTS", raising=False)
    yield tmp_path


def write_tone_wav(path, *, seconds: float = 0.5, rate: int = 16000,
                   freq: float = 440.0) -> bytes:
    """Write a real PCM16 mono sine WAV via stdlib wave; returns the pcm bytes."""
    frames = int(seconds * rate)
    pcm = bytearray()
    for i in range(frames):
        sample = int(12000 * math.sin(2 * math.pi * freq * i / rate))
        pcm += struct.pack("<h", sample)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(pcm))
    return bytes(pcm)


@pytest.fixture
def tone_wav(tmp_path):
    path = tmp_path / "tone.wav"
    pcm = write_tone_wav(path)
    return path, pcm
