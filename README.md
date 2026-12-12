# agents-ears

Local media/voice input MCP server and CLI for AI coding agents — the ears
to agents-voice's mouth. Zero cloud: wake-word, VAD, STT, meeting detection
and capture run on the host's own engines.

```bash
pip install agents-ears[engine,capture]
agents-ears config --models-dir <dir> --keyword "HEY KLANKER"
agents-ears status        # engine/model/watcher/capture probe
agents-ears watch start   # ConsentStore mic watcher → meeting.detected topics
agents-ears transcribe meeting.wav
agents-ears serve         # FastMCP stdio
```

See `AGENTS.md` for the model lane layout and design contract.
