"""JSONL topic spool — voice.state, meeting.detected, transcript.delta.

Host-local append-only files under <host>/run/ears_topics/<topic>.jsonl.
Producers (watch daemon, listen lane, capture) append; consumers (kernel
verbs, plugins via meeting.events) tail. Honest, greppable, no broker.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .config import topics_dir

VALID_TOPICS = ("voice.state", "meeting.detected", "meeting.ended", "transcript.delta", "capture.state", "wake.detected")


def topic_path(topic: str) -> Path:
    safe = topic.replace("/", "_").replace("..", "_")
    return topics_dir() / f"{safe}.jsonl"


def emit(topic: str, **fields) -> dict:
    row = {"topic": topic, "ts": time.time(), **fields}
    p = topic_path(topic)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def tail(topic: str, n: int = 50, since: float = 0.0) -> List[dict]:
    p = topic_path(topic)
    if not p.is_file():
        return []
    rows: List[dict] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ts", 0) >= since:
                rows.append(row)
    return rows[-n:] if n else rows


def tail_all(n: int = 50, since: float = 0.0) -> Dict[str, List[dict]]:
    return {t: tail(t, n=n, since=since) for t in VALID_TOPICS}
