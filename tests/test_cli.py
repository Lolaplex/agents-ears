from __future__ import annotations

import json

from agents_ears.__main__ import main


def test_status(capsys):
    assert main(["status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["keywords"] == ["HEY KLANKER"]
    assert "audio_backend" in out


def test_devices(capsys):
    assert main(["devices"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "devices" in out
    assert isinstance(out["devices"], list)


def test_consent(capsys):
    assert main(["consent"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "active" in out


def test_keywords_list_add_remove(capsys):
    assert main(["keywords", "list"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert any("HEY KLANKER" in k for k in out["keywords"])

    assert main(["keywords", "add", "--phrase", "ok agent", "--boost", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert "OK AGENT :2" in out["added"]

    assert main(["keywords", "remove", "--phrase", "ok agent"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True

    assert main(["keywords", "list"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert not any("OK AGENT" in k for k in out["keywords"])


def test_keywords_export(capsys):
    assert main(["keywords", "export"]) == 0
    out = capsys.readouterr().out
    assert "HEY KLANKER" in out
    assert ":" in out and "#" in out


def test_config_show_and_set(capsys):
    assert main(["config"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["config"]["sample_rate"] == 16000

    assert main(["config", "--set", "sample_rate=8000"]) == 0
    capsys.readouterr()
    assert main(["config"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["config"]["sample_rate"] == 8000

    assert main(["config", "--set", "loopback_enabled=true"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["config"]["loopback_enabled"] is True


def test_search_empty_index(capsys):
    assert main(["search", "anything"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["results"] == []


def test_transcribe_missing_file_loud(capsys):
    assert main(["transcribe", "missing.wav"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert "error" in out


def test_ocr_missing_image_loud(capsys):
    assert main(["ocr", "missing.png"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False


def test_no_command_prints_help(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()
