# agents-ears

Ears for AI coding agents: meeting detection, wake-word keyword spotting,
speech-to-text, screen OCR, and full-text transcript search — stdlib-first,
zero heavy required dependencies.

Symmetric to [agents-voice](https://github.com/Lolaplex/agents-voice)
(the mouth): agents-ears is the input plane. Voice stays for concise spoken
summaries out; ears is for everything that comes in.

## Install

```bash
pip install agents-ears            # core: config, topics, consent, CLI, MCP shim
pip install agents-ears[audio]     # live mic/loopback capture backends
pip install agents-ears[stt]       # sherpa-onnx keyword spotting + transcription
pip install agents-ears[ocr]       # rapidocr screen text extraction
pip install agents-ears[vec]       # sqlite-vec semantic extension hook
pip install agents-ears[mcp]       # legacy FastMCP fallback (agents-workspace shim preferred)
```

## Commands

```bash
agents-ears status                      # backend/config readiness probe
agents-ears devices                     # list audio input devices
agents-ears consent                     # which apps currently hold the mic
agents-ears keywords list|add|remove|export
agents-ears transcribe file.wav         # transcribe a WAV via sherpa-onnx
agents-ears ocr image.png               # OCR one image
agents-ears search "query"              # FTS5 search over transcripts + OCR
agents-ears config [--set key value]    # inspect/update <host>/ears.json
agents-ears serve                       # FastMCP server (ears_* tools)
```

## File transcription

`agents_ears.transcribe(path)` turns any audio file into text through one
public function, picking the first ready provider — eureka (`eureka_url`
in `ears.json`), Groq (`GROQ_API_KEY`), OpenAI (`OPENAI_API_KEY`) or local
faster-whisper — or the provider you pin via `provider=` /
`transcribe_provider`. Failures are loud: `TranscribeUnavailable` when
nothing is set up, `TranscribeFailed` carrying the provider's own error
text (never a key) when the upstream fails or returns nothing.

## Architecture

- **ABI topic bus** (`topics.py`): typed events `voice.state`,
  `meeting.detected`, `transcript.delta`, `screen.ocr` with in-process
  subscribe/publish/history plus an optional JSONL spool (`AGENTS_EARS_EVENTS`).
- **Consent watcher** (`consent.py`): reads the Windows microphone
  ConsentStore registry hive (stdlib `winreg`, injectable reader for tests)
  and diffs active mic sessions into `meeting.detected` started/ended events,
  classifying Teams/Zoom/Discord/Meet/Webex/Slack/Skype/OBS/Chrome/Edge.
- **Capture** (`capture.py`): stdlib `wave` for files; live capture through
  optional `pyaudiowpatch` (Windows) / `sounddevice` (POSIX) extras — a loud
  error, never a silent fallback, when the extra is missing.
- **STT** (`stt.py`): sherpa-onnx keyword authoring (`<phrase> :<boost>
  #<threshold> @<label>`) plus lazy inference engines; `recognizer_fn` /
  `kws_fn` injection points keep tests deterministic.
- **OCR** (`ocr.py`): optional `rapidocr-onnxruntime` behind `OcrHook`,
  emitting `screen.ocr` events.
- **Index** (`index.py`): SQLite FTS5 over `transcripts` and `ocr_frames`
  at `<host>/users/<owner>/ears_index.db`, optional `sqlite-vec` hook.
- **MCP** (`mcp_server.py`): `ears_status`, `ears_list_devices`,
  `ears_consent_check`, `ears_keywords`, `ears_transcribe`, `ears_ocr`,
  `ears_search` on the `agents_workspace.mcpserve` shim (FastMCP fallback).

## Config

`<host>/ears.json` (`AGENTS_EARS_CONFIG` overrides, fallback
`~/.agents/ears.json`): sample rate, channels, STT backend/model dir,
language, keywords with boost/threshold, OCR toggle, consent poll interval,
loopback toggle.
