from __future__ import annotations

import json

from agents_ears.index import TranscriptIndex
from agents_ears.mcp_server import (
    ears_consent_check,
    ears_keywords,
    ears_list_devices,
    ears_ocr,
    ears_search,
    ears_status,
    ears_transcribe,
)


def test_ears_status():
    out = json.loads(ears_status())
    assert out["ok"] is True
    assert out["keywords"] == ["HEY KLANKER"]
    assert "audio_backend" in out
    assert "index" in out


def test_ears_list_devices():
    out = json.loads(ears_list_devices())
    assert "devices" in out
    assert isinstance(out["devices"], list)


def test_ears_consent_check():
    out = json.loads(ears_consent_check())
    assert "active" in out


def test_ears_keywords_list_add_remove():
    out = json.loads(ears_keywords("list"))
    assert out["ok"] is True
    assert any("HEY KLANKER" in k for k in out["keywords"])

    out = json.loads(ears_keywords("add", phrase="hey testing", boost=2.0))
    assert out["ok"] is True
    assert "HEY TESTING :2" in out["added"]

    out = json.loads(ears_keywords("list"))
    assert any("HEY TESTING" in k for k in out["keywords"])

    out = json.loads(ears_keywords("remove", phrase="hey testing"))
    assert out["ok"] is True

    out = json.loads(ears_keywords("list"))
    assert not any("HEY TESTING" in k for k in out["keywords"])


def test_ears_keywords_add_requires_phrase():
    out = json.loads(ears_keywords("add", phrase=""))
    assert out["ok"] is False


def test_ears_transcribe_missing_file():
    out = json.loads(ears_transcribe("missing.wav"))
    assert out["ok"] is False
    assert "error" in out


def test_ears_ocr_missing_image():
    out = json.loads(ears_ocr("missing.png"))
    assert out["ok"] is False


def test_ears_search_roundtrip():
    index = TranscriptIndex()
    index.add_transcript("the deployment pipeline is green")
    index.close()
    out = json.loads(ears_search("deployment"))
    assert out["ok"] is True
    assert len(out["results"]) == 1
    assert "pipeline" in out["results"][0]["text"]


def test_ears_search_empty():
    out = json.loads(ears_search("nomatchzebra"))
    assert out["ok"] is True
    assert out["results"] == []
