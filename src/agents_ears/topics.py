"""ABI topic bus for agents-ears.

Typed events on four canonical topics — ``voice.state``,
``meeting.detected``, ``transcript.delta``, ``screen.ocr`` — with
in-process subscribe/publish/history plus an optional JSONL spool writer
(``AGENTS_EARS_EVENTS``) so external consumers can tail the event plane.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock

TOPIC_VOICE_STATE = "voice.state"
TOPIC_MEETING_DETECTED = "meeting.detected"
TOPIC_TRANSCRIPT_DELTA = "transcript.delta"
TOPIC_SCREEN_OCR = "screen.ocr"

ALL_TOPICS = (
    TOPIC_VOICE_STATE,
    TOPIC_MEETING_DETECTED,
    TOPIC_TRANSCRIPT_DELTA,
    TOPIC_SCREEN_OCR,
)


@dataclass
class VoiceStateEvent:
    state: str  # listening | transcribing | idle | wake
    backend: str = ""
    detail: str = ""
    ts: float = 0.0

    topic = TOPIC_VOICE_STATE


@dataclass
class MeetingDetectedEvent:
    state: str  # started | ended
    app: str
    kind: str = "unknown"  # meeting app family or 'unknown'
    pid_path: str = ""
    ts: float = 0.0

    topic = TOPIC_MEETING_DETECTED


@dataclass
class TranscriptDeltaEvent:
    text: str
    final: bool = False
    source: str = "mic"  # mic | loopback | file
    keyword: str = ""
    lang: str = ""
    ts: float = 0.0

    topic = TOPIC_TRANSCRIPT_DELTA


@dataclass
class ScreenOcrEvent:
    text: str
    source: str = "screen"
    image_path: str = ""
    boxes: int = 0
    ts: float = 0.0

    topic = TOPIC_SCREEN_OCR


_EVENT_TYPES = {
    TOPIC_VOICE_STATE: VoiceStateEvent,
    TOPIC_MEETING_DETECTED: MeetingDetectedEvent,
    TOPIC_TRANSCRIPT_DELTA: TranscriptDeltaEvent,
    TOPIC_SCREEN_OCR: ScreenOcrEvent,
}


def event_topic(event) -> str:
    topic = getattr(type(event), "topic", "") or getattr(event, "topic", "")
    if topic not in ALL_TOPICS:
        raise ValueError(f"unknown event topic for {type(event).__name__}")
    return topic


def serialize_event(event) -> dict:
    topic = event_topic(event)  # validates first — never asdict a non-event
    data = asdict(event)
    data.pop("topic", None)
    return {
        "topic": event_topic(event),
        "type": type(event).__name__,
        "data": data,
    }


class TopicBus:
    """In-process pub/sub with bounded history and optional JSONL spool."""

    def __init__(self, *, history_limit: int = 512, spool_path: Path | str | None = None):
        self._subs: dict[str, list] = {}
        self._history: list[dict] = []
        self._history_limit = int(history_limit)
        self._lock = Lock()
        if spool_path is None:
            env = os.environ.get("AGENTS_EARS_EVENTS", "").strip()
            spool_path = env or None
        self._spool_path = Path(spool_path) if spool_path else None

    def subscribe(self, topic: str, callback) -> None:
        if topic not in ALL_TOPICS:
            raise ValueError(f"unknown topic: {topic}")
        with self._lock:
            self._subs.setdefault(topic, []).append(callback)

    def unsubscribe(self, topic: str, callback) -> None:
        with self._lock:
            subs = self._subs.get(topic, [])
            if callback in subs:
                subs.remove(callback)

    def publish(self, event) -> dict:
        record = serialize_event(event)
        record["id"] = uuid.uuid4().hex
        record["published_at"] = time.time()
        with self._lock:
            self._history.append(record)
            if len(self._history) > self._history_limit:
                del self._history[: len(self._history) - self._history_limit]
            subs = list(self._subs.get(record["topic"], []))
        self._spool(record)
        for callback in subs:
            callback(event)
        return record

    def history(self, topic: str | None = None, *, limit: int | None = None) -> list[dict]:
        with self._lock:
            rows = list(self._history)
        if topic is not None:
            rows = [r for r in rows if r["topic"] == topic]
        if limit is not None:
            rows = rows[-int(limit):]
        return rows

    def _spool(self, record: dict) -> None:
        if self._spool_path is None:
            return
        try:
            self._spool_path.parent.mkdir(parents=True, exist_ok=True)
            with self._spool_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        except OSError:
            pass


_default_bus: TopicBus | None = None


def default_bus() -> TopicBus:
    global _default_bus
    if _default_bus is None:
        _default_bus = TopicBus()
    return _default_bus


def reset_default_bus() -> None:
    global _default_bus
    _default_bus = None
