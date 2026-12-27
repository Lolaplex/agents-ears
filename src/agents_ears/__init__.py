"""agents-ears — local media/voice input for AI coding agents.

Symmetric to agents-voice (the mouth): meeting detection via ConsentStore,
wake-word KWS, VAD, streaming + offline STT, eureka --ear backend, mic/
loopback capture, screen OCR, FTS5 transcript search — all local, typed
events on the ABI topic bus with a durable JSONL spool, zero cloud.
"""

__version__ = "0.2.0"


from .transcribe import (  # noqa: E402  — stdlib-only module, cheap import
    TranscribeFailed,
    TranscribeUnavailable,
    transcribe,
)
from .transcribe import status as transcribe_status  # noqa: E402
