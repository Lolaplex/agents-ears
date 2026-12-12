# AGENTS.md — agents-ears Developer Guidelines

## Architecture Principles

- **Ears for coding agents**: local media/voice input MCP server and CLI —
  wake-word KWS, VAD, streaming + offline STT (sherpa-onnx), meeting
  detection (ConsentStore mic watcher), mic/loopback capture, RapidOCR
  (planned), sqlite-vec index (planned). Symmetric to agents-voice (the mouth).
- **Zero cloud, stdlib-first shell**: config, topics spool, watcher and CLI
  are stdlib; `sherpa-onnx` / `pyaudiowpatch` are optional extras
  (`agents-ears[engine,capture]`) — every command degrades honestly when a
  seam is absent, never silent.
- **Detection ≠ capture**: the ConsentStore watcher only reports mic-holding
  processes (meeting.detected/ended topics). Recording is always an explicit
  caller decision — the watcher never buffers audio.
- **Topics over broker**: `voice.state`, `meeting.detected`, `meeting.ended`,
  `transcript.delta`, `capture.state` append to `<host>/run/ears_topics/*.jsonl`
  — host-local, greppable, tailable.

## Model layout (instance-global, never per-workspace)

`<models_dir>/` lanes — `agents-ears config --models-dir <dir>`:

| Lane | Pack | Notes |
|---|---|---|
| `kws/` | sherpa-onnx-kws-zipformer-gigaspeech-3.3M | fp32 pack — the `-mobile` int8 encoder hits an ORT Reshape bug on Windows |
| `asr-streaming/` | sherpa-onnx-streaming-zipformer-en | online recognizer for the live lane |
| `asr-offline/` | sherpa-onnx-whisper-tiny (or larger) | batch lane |
| `vad/` | silero_vad.onnx | segmenter |

Keywords file is BPE-decomposed lines (`▁HE Y ▁K LA N K ER`), not words —
decompose against the model's `tokens.txt`.

## Commands

- `agents-ears serve` — FastMCP stdio (ears_status, ears_transcribe,
  ears_kws_test, meeting_status, meeting_watch, ears_capture, ears_events)
- `agents-ears status|transcribe PATH|kws-test PATH|watch|capture|events|config`
- `agents-ears watch start` — foreground ConsentStore watcher
- Tests: `python tests/run_all_tests.py`

## Captured gotchas

- cp1252: console/file writes need explicit UTF-8 — BPE `▁` crashes the
  default Windows codepage (`PYTHONIOENCODING=utf-8` / `encoding="utf-8"`).
- Piper TTS voice packs fail on the Windows sherpa wheel (`no frontend
  available`) — that's agents-voice's problem; ears only hears.
- Whole-mix WASAPI loopback is the Win10 base; per-app process loopback
  needs Win 20348+ — gate it, never silent-degrade.
