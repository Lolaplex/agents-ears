"""ABI topic bus for agents-ears.

Typed events on four canonical topics — ``voice.state``,
``meeting.detected``, ``transcript.delta``, ``screen.ocr`` — with
in-process subscribe/publish/history plus two spool lanes:

- ``AGENTS_EARS_EVENTS``: one combined JSONL file (v0.1 shape).
- per-topic JSONL files under ``<host>/run/ears_topics/`` — the durable,
  cross-process surface the kernel tails (meeting.events, transcript
  consumers). ``default_bus()`` wires this on; ad-hoc buses stay
  in-memory unless ``spool_dir`` is passed.

``emit()`` is the producer-side compat API (``emit(topic, **fields)``):
canonical topics map onto typed events and flow through the bus; the
helper topics ``capture.state``/``wake.detected``/``meeting.ended``
mirror onto their canonical events (``voice.state``/``meeting.detected``).
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock

from .config import topics_dir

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
    # Live-lane extras (v0.2): speaker cluster label, decode lane and the
    # utterance window inside the capture — all optional, plain None/"".
    speaker: str = ""
    lane: str = ""
    t0: float | None = None
    t1: float | None = None
    capture_s: float | None = None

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

    def __init__(self, *, history_limit: int = 512, spool_path: Path | str | None = None,
                 spool_dir: Path | str | None = None):
        self._subs: dict[str, list] = {}
        self._history: list[dict] = []
        self._history_limit = int(history_limit)
        self._lock = Lock()
        if spool_path is None:
            env = os.environ.get("AGENTS_EARS_EVENTS", "").strip()
            spool_path = env or None
        self._spool_path = Path(spool_path) if spool_path else None
        self._spool_dir = Path(spool_dir) if spool_dir else None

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
        if self._spool_path is not None:
            try:
                self._spool_path.parent.mkdir(parents=True, exist_ok=True)
                with self._spool_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            except OSError:
                pass
        if self._spool_dir is not None:
            # Per-topic durable spool — the flat {"topic","ts",**data} shape
            # the kernel tails cross-process (meeting.events, transcript
            # consumers). Filtered by topic file, not by consumer position.
            try:
                row = {
                    "topic": record["topic"],
                    "ts": record["published_at"],
                    "id": record["id"],
                    **record.get("data", {}),
                }
                path = topic_path(record["topic"], root=self._spool_dir)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError:
                pass


_default_bus: TopicBus | None = None


def default_bus() -> TopicBus:
    global _default_bus
    if _default_bus is None:
        _default_bus = TopicBus(spool_dir=topics_dir())
    return _default_bus


def reset_default_bus() -> None:
    global _default_bus
    _default_bus = None


# ---------------------------------------------------------------------------
# Producer-side compat API + cross-process tails (v0.2).
#
# emit(topic, **fields) is what capture/listen/wake/watch call. Canonical
# topics map onto typed events and flow through the default bus — spool
# row + subscribers in one write path. Helper topics (capture.state,
# wake.detected, meeting.ended) mirror onto canonical events; unmappable
# topics still get a raw spool row.
# ---------------------------------------------------------------------------

SPOOL_TOPICS = ALL_TOPICS + (
    "meeting.ended",
    "capture.state",
    "wake.detected",
)


def topic_path(topic: str, root: Path | None = None) -> Path:
    safe = topic.replace("/", "_").replace("..", "_")
    return (root or topics_dir()) / f"{safe}.jsonl"


def _to_event(topic: str, fields: dict):
    """Best-effort emit fields -> typed event. None = no canonical event."""
    f = dict(fields)
    if topic == TOPIC_TRANSCRIPT_DELTA:
        return TranscriptDeltaEvent(
            text=str(f.get("text", "")),
            final=bool(f.get("final", False)),
            source=str(f.get("source", "mic")),
            keyword=str(f.get("keyword", "")),
            lang=str(f.get("lang", "")),
            ts=float(f.get("ts", 0.0) or 0.0),
            speaker=str(f.get("speaker", "")),
            lane=str(f.get("lane", "")),
            t0=f.get("t0"),
            t1=f.get("t1"),
            capture_s=f.get("capture_s"),
        )
    if topic in (TOPIC_VOICE_STATE, "capture.state", "wake.detected"):
        if topic == "wake.detected" or f.get("wake"):
            state = "wake" if f.get("wake", True) else "idle"
            detail = str(f.get("keyword", "") or f.get("source", ""))
        else:
            listening = f.get("listening")
            state = str(
                f.get("state")
                or ("listening" if listening else "idle" if listening is not None else "")
                or "idle"
            )
            detail = str(f.get("detail", "") or f.get("source", ""))
        return VoiceStateEvent(
            state=state,
            backend=str(f.get("backend", "")),
            detail=detail,
            ts=float(f.get("ts", 0.0) or 0.0),
        )
    if topic in (TOPIC_MEETING_DETECTED, "meeting.ended"):
        state = "ended" if topic == "meeting.ended" else str(f.get("state", "started"))
        return MeetingDetectedEvent(
            state=state,
            app=str(f.get("app", "") or f.get("process", "")),
            kind=str(f.get("kind", "unknown")),
            pid_path=str(f.get("pid_path", "") or f.get("path", "")),
            ts=float(f.get("ts", 0.0) or 0.0),
        )
    return None


def emit(topic: str, **fields) -> dict:
    """Producer-side API: canonical topics flow through the bus (typed
    event + canonical spool row + subscribers). Helper topics
    (capture.state, wake.detected, meeting.ended) mirror onto the
    canonical event AND keep a raw row under the emitted name, so tails
    of either name find it. Unmappable topics get the raw row only."""
    event = _to_event(topic, fields)
    if event is not None:
        record = default_bus().publish(event)
        if event_topic(event) == topic:
            return record
    row = {"topic": topic, "ts": time.time(), **fields}
    path = topic_path(topic)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return row


def tail(topic: str, n: int = 50, since: float = 0.0) -> list[dict]:
    """Cross-process tail of one topic's durable spool file."""
    path = topic_path(topic)
    if not path.is_file():
        return []
    rows: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("ts", 0) >= since:
                    rows.append(row)
    except OSError:
        return []
    return rows[-n:] if n else rows


def tail_all(n: int = 50, since: float = 0.0) -> dict[str, list[dict]]:
    return {t: tail(t, n=n, since=since) for t in SPOOL_TOPICS}
