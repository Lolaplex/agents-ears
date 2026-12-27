# Changelog

## 0.1.0 (unreleased)

- `agents_ears.transcribe()`: file-to-text across eureka/Groq/OpenAI/faster-whisper with automatic provider pick, `transcribe_provider` config pin, `transcribe_status()` probe, and key-safe error surfacing.

- Initial work plane: config, ABI topic bus, ConsentStore mic watcher,
  audio capture surface, sherpa-onnx keyword authoring + STT engines,
  OCR hook, FTS5 transcript index, MCP server, and CLI.
- Transcripts are kept with the owner (`users/<owner>/ears_index.db`) instead of
  host-wide. An existing index moves on first use.
