from __future__ import annotations

from agents_ears.consent import (
    ConsentWatcher,
    active_apps,
    classify_app,
    consent_report,
)
from agents_ears.topics import TopicBus

TEAMS = r"C#\Program Files#Teams.exe"
CHROME = r"C#\Program Files#chrome.exe"
NOTEPAD = r"C#\Windows#notepad.exe"


def _snapshot(entries: dict) -> dict:
    return dict(entries)


def test_classify_meeting_apps():
    assert classify_app("Teams.exe") == "teams"
    assert classify_app("zoom.us.exe") == "zoom"
    assert classify_app("Discord.exe") == "discord"
    assert classify_app("chrome.exe") == "chrome"
    assert classify_app("msedge.exe") == "msedge"
    assert classify_app("slack.exe") == "slack"
    assert classify_app("obs64.exe") == "obs"
    assert classify_app("webexmta.exe") == "webex"
    assert classify_app("skype.exe") == "skype"
    assert classify_app("meet.google.exe") == "meet"
    assert classify_app("notepad.exe") == "unknown"
    assert classify_app("") == "unknown"


def test_active_rule():
    snapshot = {
        TEAMS: {"LastUsedTimeStart": 100, "LastUsedTimeStop": 0},   # active
        CHROME: {"LastUsedTimeStart": 100, "LastUsedTimeStop": 200},  # ended
        NOTEPAD: {"LastUsedTimeStart": 0, "LastUsedTimeStop": 0},   # never used
    }
    active = active_apps(snapshot)
    assert list(active) == [TEAMS]
    assert active[TEAMS].kind == "teams"


def test_watcher_started_then_ended():
    state = {"snap": {}}
    bus = TopicBus()
    watcher = ConsentWatcher(bus, reader=lambda: state["snap"], poll_interval_s=0.1)

    # nothing active initially
    assert watcher.poll(now=1.0) == []

    # teams opens the mic -> one started event
    state["snap"] = _snapshot({TEAMS: {"LastUsedTimeStart": 50, "LastUsedTimeStop": 0}})
    events = watcher.poll(now=2.0)
    assert len(events) == 1
    assert events[0].state == "started"
    assert events[0].kind == "teams"
    assert events[0].app == "Teams.exe"

    # steady state: no spurious events
    assert watcher.poll(now=3.0) == []

    # teams releases the mic -> ended event
    state["snap"] = _snapshot({TEAMS: {"LastUsedTimeStart": 50, "LastUsedTimeStop": 90}})
    events = watcher.poll(now=4.0)
    assert len(events) == 1
    assert events[0].state == "ended"
    assert events[0].kind == "teams"

    history = bus.history("meeting.detected")
    assert [r["data"]["state"] for r in history] == ["started", "ended"]


def test_watcher_multiple_apps_diff():
    state = {"snap": _snapshot({
        TEAMS: {"LastUsedTimeStart": 10, "LastUsedTimeStop": 0},
    })}
    bus = TopicBus()
    watcher = ConsentWatcher(bus, reader=lambda: state["snap"])
    watcher.poll(now=1.0)
    # chrome joins, teams stays: exactly one started event
    state["snap"] = _snapshot({
        TEAMS: {"LastUsedTimeStart": 10, "LastUsedTimeStop": 0},
        CHROME: {"LastUsedTimeStart": 20, "LastUsedTimeStop": 0},
    })
    events = watcher.poll(now=2.0)
    assert len(events) == 1
    assert events[0].kind == "chrome"
    assert events[0].state == "started"


def test_consent_report_injectable():
    report = consent_report(reader=lambda: {
        TEAMS: {"LastUsedTimeStart": 5, "LastUsedTimeStop": 0},
    })
    assert report["ok"] is True
    assert report["active"][0]["kind"] == "teams"
    assert report["entries"] == 1


def test_consent_report_empty_off_windows():
    report = consent_report(reader=dict)
    assert report["ok"] is True
    assert report["active"] == []
