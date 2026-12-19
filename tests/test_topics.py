from __future__ import annotations

import json

import pytest

from agents_ears.topics import (
    MeetingDetectedEvent,
    ScreenOcrEvent,
    TopicBus,
    TranscriptDeltaEvent,
    VoiceStateEvent,
)


def test_publish_subscribe_and_history():
    bus = TopicBus()
    seen = []
    bus.subscribe("voice.state", seen.append)
    event = VoiceStateEvent(state="listening", backend="sherpa-onnx", ts=1.0)
    record = bus.publish(event)
    assert seen == [event]
    assert record["topic"] == "voice.state"
    assert record["type"] == "VoiceStateEvent"
    assert record["data"]["state"] == "listening"
    history = bus.history("voice.state")
    assert len(history) == 1
    assert bus.history("transcript.delta") == []


def test_all_four_topics():
    bus = TopicBus()
    bus.publish(VoiceStateEvent(state="idle", ts=1.0))
    bus.publish(MeetingDetectedEvent(state="started", app="Teams.exe", kind="teams", ts=2.0))
    bus.publish(TranscriptDeltaEvent(text="hallo", final=True, ts=3.0))
    bus.publish(ScreenOcrEvent(text="screen text", ts=4.0))
    topics = [r["topic"] for r in bus.history()]
    assert topics == ["voice.state", "meeting.detected", "transcript.delta", "screen.ocr"]


def test_unknown_topic_subscription_rejected():
    bus = TopicBus()
    with pytest.raises(ValueError):
        bus.subscribe("bogus.topic", lambda e: None)


def test_unknown_event_rejected():
    bus = TopicBus()

    class NotAnEvent:
        pass

    with pytest.raises(ValueError):
        bus.publish(NotAnEvent())


def test_history_limit():
    bus = TopicBus(history_limit=5)
    for i in range(10):
        bus.publish(VoiceStateEvent(state=f"s{i}", ts=float(i)))
    history = bus.history()
    assert len(history) == 5
    assert history[-1]["data"]["state"] == "s9"


def test_jsonl_spool(tmp_path, monkeypatch):
    spool = tmp_path / "events.jsonl"
    monkeypatch.setenv("AGENTS_EARS_EVENTS", str(spool))
    bus = TopicBus()
    bus.publish(TranscriptDeltaEvent(text="spooled", ts=1.0))
    lines = spool.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["topic"] == "transcript.delta"
    assert record["data"]["text"] == "spooled"


def test_unsubscribe():
    bus = TopicBus()
    seen = []
    bus.subscribe("voice.state", seen.append)
    bus.unsubscribe("voice.state", seen.append)
    bus.publish(VoiceStateEvent(state="idle", ts=1.0))
    assert seen == []
