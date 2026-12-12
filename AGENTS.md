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
| `speaker/` | wespeaker_en_voxceleb_resnet34_LM.onnx | generic speaker embeddings — clusters SPEAKER_N; no enrollment |

`agents-ears models list|fetch <pack|all>` resolves and downloads any of
the above from the pinned sherpa-onnx release assets — that is the setup
path for a new host, no manual model wrangling.

Keywords file is BPE-decomposed lines (`▁HE Y ▁K LA N K ER`), not words —
decompose against the model's `tokens.txt`.

## Commands

- `agents-ears serve` — FastMCP stdio (ears_status, ears_transcribe,
  ears_kws_test, meeting_status, meeting_watch, ears_capture, ears_listen,
  ears_wake, ears_events)
- `agents-ears status|transcribe PATH|kws-test PATH|watch|capture|listen|wake|events|config`
- `agents-ears watch start` — foreground ConsentStore watcher
- `agents-ears listen start` — live transcript lane (capture -> streaming
  ASR -> transcript.delta; SPEAKER placeholder until speaker.diarize)
- `agents-ears wake start` — wake-word lane (capture -> KWS spotter ->
  wake.detected rows; detection only, routing is the caller's)
- `agents-ears listen start --vad` — utterance lane (silero segments ->
  offline whisper -> bounded final deltas, silence never decoded)
- `agents-ears models fetch speaker` — then `speaker.diarize` clusters a
  meeting wav into SPEAKER_N turns (VAD -> ~4s windows -> wespeaker
  embeddings -> greedy cosine clustering, threshold 0.65)
- Tests: `python tests/run_all_tests.py`

## Captured gotchas

- cp1252: console/file writes need explicit UTF-8 — BPE `▁` crashes the
  default Windows codepage (`PYTHONIOENCODING=utf-8` / `encoding="utf-8"`).
- Piper TTS voice packs fail on the Windows sherpa wheel (`no frontend
  available`) — that's agents-voice's problem; ears only hears.
- Whole-mix WASAPI loopback is the Win10 base; per-app process loopback
  needs Win 20348+ — gate it, never silent-degrade.
- ConsentStore lives at `CapabilityAccessManager\ConsentStore\microphone`
  (HKCU) — the `DeviceAccess\Global\{GUID}` hive is a legacy stub, empty on
  modern builds. Win32 apps nest under `NonPackaged` keyed by full exe
  path; allowlists match the leaf basename.
- Diarize: ~2s windows are content-confounded — same-voice cosine can dip
  below cross-voice. 4s windows separate cleanly (measured: same 0.76–0.82
  vs cross 0.36–0.56 on two SAPI voices). Greedy online clustering; a
  window straddling a speaker change is the known miss — pyannote
  segmentation is the upgrade path, not more threshold tuning.
- `Vad.front` is a sherpa-onnx PROPERTY — calling it invokes the
  SpeechSegment (TypeError). `empty()`/`pop()` are methods.
- Detection latency: `RegNotifyChangeKeyValue` on the mic hive is the fast
  path — consent-write -> event ~34ms measured. The poll interval is a
  backstop only (notifications can be dropped under load).
- `LastUsedTimeStop==0` also means "crashed while holding" — dead entries
  stay 0 forever. `meeting_holders` liveness-checks NonPackaged image
  paths (psapi) and drops phantoms; never report a dead process as a
  meeting.
- ConsentStore registers the real process image, not the launched shim —
  a renamed venv `python.exe` records as the base interpreter's path.
- Consent entries only materialize when audio actually flows (frame
  reads), not at stream open.
