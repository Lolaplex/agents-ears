"""transcribe.py provider routing — every network touch patched, no real I/O."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from agents_ears import (
    TranscribeFailed,
    TranscribeUnavailable,
    transcribe,
    transcribe_status,
)
from agents_ears.config import EarsConfig


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("GROQ_API_KEY", "OPENAI_API_KEY", "AGENTS_EUREKA_URL"):
        monkeypatch.delenv(var, raising=False)


class FakeResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def http_error(body: dict, code: int = 400) -> urllib.error.HTTPError:
    raw = json.dumps(body).encode()
    return urllib.error.HTTPError(
        "https://api.groq.com/x", code, "Bad Request", {}, io.BytesIO(raw)
    )


@pytest.fixture
def capture(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        return FakeResponse({"text": "hello world"})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return calls


def test_automatic_order_groq_before_openai(tone_wav, capture, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    path, pcm = tone_wav
    out = transcribe(path)
    assert out["provider"] == "groq"
    assert out["text"] == "hello world"
    assert capture[0].full_url.startswith("https://api.groq.com/")


def test_automatic_openai_when_no_groq(tone_wav, capture, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    path, _ = tone_wav
    out = transcribe(path)
    assert out["provider"] == "openai"
    assert out["model"] == "whisper-1"
    assert capture[0].full_url.startswith("https://api.openai.com/")


def test_automatic_eureka_first(tone_wav, monkeypatch):
    from agents_ears import engine

    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    seen = {}

    def fake_file(self, p):
        seen["url"] = self._url
        return "eureka text"

    monkeypatch.setattr(engine.EurekaAsr, "transcribe_file", fake_file)
    path, _ = tone_wav
    cfg = EarsConfig(eureka_url="http://127.0.0.1:8787")
    out = transcribe(path, config=cfg)
    assert out["provider"] == "eureka"
    assert out["text"] == "eureka text"
    assert seen["url"] == "http://127.0.0.1:8787/v1/audio/transcriptions"


def test_configured_provider_wins(tone_wav, capture, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    path, _ = tone_wav
    cfg = EarsConfig(eureka_url="http://127.0.0.1:8787", transcribe_provider="openai")
    out = transcribe(path, config=cfg)
    assert out["provider"] == "openai"


def test_alias_local_whisper(tone_wav, monkeypatch):
    path, _ = tone_wav
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name: object() if name == "faster_whisper" else None
    )
    import sys
    import types

    class FakeWhisper:
        def __init__(self, model, device=None, compute_type=None):
            assert model == "small"

        def transcribe(self, p):
            seg = types.SimpleNamespace(text=" local text ")
            return [seg], None

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeWhisper
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    out = transcribe(path, provider="local-whisper")
    assert out["provider"] == "local"
    assert out["text"] == "local text"


def test_multipart_carries_model_file_and_key_in_header_only(tone_wav, capture, monkeypatch):
    key = "super-secret-groq-key"
    monkeypatch.setenv("GROQ_API_KEY", key)
    path, pcm = tone_wav
    transcribe(path)
    req = capture[0]
    body = bytes(req.data)
    assert b'name="model"' in body
    assert b"whisper-large-v3-turbo" in body
    assert pcm in body
    assert req.headers.get("Authorization") == f"Bearer {key}"
    # The key is in the header only, never inside the multipart body.
    assert key.encode() not in body


def test_upstream_error_reaches_failed_without_key(tone_wav, monkeypatch):
    key = "sk-leak-me-not"
    monkeypatch.setenv("GROQ_API_KEY", key)

    def failing(req, timeout=None):
        raise http_error({"error": {"message": f"bad request, key {key} rejected"}})

    monkeypatch.setattr("urllib.request.urlopen", failing)
    path, _ = tone_wav
    with pytest.raises(TranscribeFailed) as err:
        transcribe(path)
    assert "bad request" in str(err.value)
    assert key not in str(err.value)


def test_empty_text_fails(tone_wav, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, timeout=None: FakeResponse({"text": "  "})
    )
    path, _ = tone_wav
    with pytest.raises(TranscribeFailed):
        transcribe(path)


def test_unknown_provider(tone_wav):
    path, _ = tone_wav
    with pytest.raises(TranscribeUnavailable):
        transcribe(path, provider="banana")


def test_missing_file_fails(tmp_path):
    with pytest.raises(TranscribeFailed):
        transcribe(tmp_path / "nope.wav", provider="groq")


def test_unavailable_when_nothing_ready(tone_wav, monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    path, _ = tone_wav
    with pytest.raises(TranscribeUnavailable):
        transcribe(path)


def test_status_ready(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    out = transcribe_status(EarsConfig())
    assert out == {"ready": True, "provider": "groq", "reason": ""}


def test_status_not_ready(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    out = transcribe_status(EarsConfig())
    assert out["ready"] is False
    assert out["reason"]


def test_status_configured_provider_missing(monkeypatch):
    out = transcribe_status(EarsConfig(transcribe_provider="groq"))
    assert out["ready"] is False
    assert out["provider"] == "groq"
    assert "GROQ_API_KEY" in out["reason"]


def test_key_from_host_vault(tone_wav, capture, monkeypatch):
    import sys
    import types

    fake = types.ModuleType("agents_workspace")
    fake.resolve_secret = lambda name, scope="host": "vault-key"
    real = sys.modules.get("agents_workspace")
    monkeypatch.setitem(sys.modules, "agents_workspace", fake)
    path, _ = tone_wav
    out = transcribe(path)
    assert out["provider"] == "groq"
    assert capture[0].headers.get("Authorization") == "Bearer vault-key"
