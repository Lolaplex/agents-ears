# AGENTS.md — agents-ears Developer Guidelines

## Architecture Principles

- **Ears for Coding Agents**: audio/meeting/screen input plane MCP server
  and CLI for AI coding agents. Symmetric to agents-voice (the mouth).
- **Zero Heavy Dependencies**: pure Python standard library core
  + `agents-workspace>=0.3.0,<1`. All hardware/ML libraries
  (`pyaudiowpatch`, `sounddevice`, `sherpa-onnx`, `numpy`,
  `rapidocr-onnxruntime`, `sqlite-vec`) are optional extras — the core
  installs and tests clean on a bare Ubuntu Python 3.12 CI runner.
- **Loud failure, never silent degradation**: starting live capture without
  the `audio` extra, or inference without `stt`/`ocr`, raises a clear error
  naming the exact `pip install` line. No stub fallbacks.
- **Deterministic tests**: every OS/hardware/ML touchpoint has an
  injectable callable (`reader`, `recognizer_fn`, `kws_fn`, `engine_fn`).
  CI never touches a real mic, registry, or model file.
- **Local configuration**: `<host>/ears.json` via `agents-workspace`,
  `AGENTS_EARS_CONFIG` override, fallback `~/.agents/ears.json`. Index at
  `<host>/ears_index.db`. Keys/model dirs are host infra, never synced.

## Commands

- Tests: `python -m pytest -q`
- Status: `python -m agents_ears status`
- Devices: `python -m agents_ears devices`
- Consent probe: `python -m agents_ears consent`
- Keywords: `python -m agents_ears keywords list`
- Transcribe: `python -m agents_ears transcribe file.wav`
- OCR: `python -m agents_ears ocr image.png`
- Search: `python -m agents_ears search "query"`
- FastMCP: `python -m agents_ears serve`

## MCP Tools

- `ears_status`, `ears_list_devices`, `ears_consent_check`,
  `ears_keywords`, `ears_transcribe`, `ears_ocr`, `ears_search`.

## Git

Base branch: `dev`. PRs target `dev`; never push directly to `dev` or `main`.
