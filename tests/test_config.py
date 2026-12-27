from __future__ import annotations

import json

from agents_ears.config import EarsConfig, config_file, load_config, save_config, update_config


def test_defaults():
    cfg = EarsConfig()
    assert cfg.sample_rate == 16000
    assert cfg.channels == 1
    assert cfg.stt_backend == "sherpa-onnx"
    assert cfg.language == "de-en"
    assert cfg.keywords == ["HEY KLANKER"]
    assert cfg.keyword_threshold == 0.25
    assert cfg.keyword_boost == 1.5
    assert cfg.ocr_enabled is True
    assert cfg.consent_poll_interval_s == 2.0
    assert cfg.loopback_enabled is False


def test_env_override_path(tmp_path):
    assert config_file() == tmp_path / "ears.json"


def test_roundtrip(tmp_path):
    cfg = EarsConfig(keywords=["HEY KLANKER", "OK AGENT"], loopback_enabled=True)
    save_config(cfg)
    loaded = load_config()
    assert loaded.keywords == ["HEY KLANKER", "OK AGENT"]
    assert loaded.loopback_enabled is True


def test_missing_file_gives_defaults():
    assert load_config().sample_rate == 16000


def test_corrupt_file_gives_defaults(tmp_path):
    (tmp_path / "ears.json").write_text("{not json", encoding="utf-8")
    assert load_config().keywords == ["HEY KLANKER"]


def test_unknown_keys_ignored(tmp_path):
    (tmp_path / "ears.json").write_text(
        json.dumps({"sample_rate": 8000, "bogus_key": 1}), encoding="utf-8")
    cfg = load_config()
    assert cfg.sample_rate == 8000
    assert not hasattr(cfg, "bogus_key")


def test_update_config(tmp_path):
    cfg = update_config(sample_rate=8000, keywords="A,B".split(","))
    assert cfg.sample_rate == 8000
    assert load_config().sample_rate == 8000


def test_update_config_unknown_key():
    try:
        update_config(nope=1)
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_index_lives_with_the_owner_and_an_old_one_moves(monkeypatch):
    import pytest

    workspace = pytest.importorskip("agents_workspace")
    from agents_ears.config import host_dir, index_file
    from agents_ears.index import TranscriptIndex

    monkeypatch.delenv("AGENTS_EARS_INDEX")
    old = host_dir() / "ears_index.db"
    index = TranscriptIndex(old)
    index.add_transcript("said before the move", source="mic")
    index.close()

    index = TranscriptIndex()
    try:
        assert index.path == index_file()
        assert index.path.parent == workspace.Host.from_env().ensure_owner_user().dir
        assert len(index.search("move")) == 1
    finally:
        index.close()
    assert not old.exists()
