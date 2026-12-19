"""Keyword authoring and sherpa-onnx STT engines for agents-ears.

``keywords.txt`` line format (sherpa-onnx keyword spotter)::

    <phrase> :<boost> #<threshold> @<label>

Inference lazily imports ``sherpa_onnx`` — never at module import time —
and both the recognizer and the keyword spotter accept injectable factory
callables so tests stay deterministic without the ``stt`` extra.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from .capture import read_wav_frames
from .topics import TopicBus, TranscriptDeltaEvent, VoiceStateEvent, default_bus

STT_EXTRA_HINT = (
    "speech-to-text requires the stt extra: "
    "pip install agents-ears[stt]"
)

_LINE_RE = re.compile(
    r"^(?P<phrase>.*?)(?:\s+:(?P<boost>[0-9.]+))?(?:\s+#(?P<threshold>[0-9.]+))?"
    r"(?:\s+@(?P<label>\S+))?\s*$"
)


@dataclass
class KeywordEntry:
    phrase: str
    boost: float = 1.5
    threshold: float = 0.25
    label: str = ""

    def __post_init__(self) -> None:
        self.phrase = validate_phrase(self.phrase)
        self.boost = float(self.boost)
        self.threshold = float(self.threshold)
        if self.boost <= 0:
            raise ValueError("keyword boost must be positive")
        if not 0 < self.threshold <= 1:
            raise ValueError("keyword threshold must be in (0, 1]")

    def format_line(self) -> str:
        line = self.phrase
        line += f" :{self.boost:g}"
        line += f" #{self.threshold:g}"
        if self.label:
            line += f" @{self.label}"
        return line


def validate_phrase(phrase: str) -> str:
    text = " ".join(str(phrase or "").split()).upper()
    if not text:
        raise ValueError("keyword phrase must be non-empty")
    if any(ch in text for ch in ":#@"):
        raise ValueError("keyword phrase must not contain ':', '#', or '@'")
    return text


def parse_keyword_line(line: str) -> KeywordEntry:
    match = _LINE_RE.match(line.strip())
    if match is None or not match.group("phrase").strip():
        raise ValueError(f"invalid keywords.txt line: {line!r}")
    return KeywordEntry(
        phrase=match.group("phrase"),
        boost=float(match.group("boost") or 1.5),
        threshold=float(match.group("threshold") or 0.25),
        label=match.group("label") or "",
    )


class KeywordAuthoring:
    """In-memory keyword set with sherpa-onnx keywords.txt import/export."""

    def __init__(self, entries: list | None = None, *,
                 default_boost: float = 1.5, default_threshold: float = 0.25) -> None:
        self.default_boost = float(default_boost)
        self.default_threshold = float(default_threshold)
        self._entries: dict[str, KeywordEntry] = {}
        for item in entries or []:
            if isinstance(item, KeywordEntry):
                self.add(item.phrase, boost=item.boost,
                         threshold=item.threshold, label=item.label)
            else:
                self.add(str(item))

    def add(self, phrase: str, *, boost: float | None = None,
            threshold: float | None = None, label: str = "") -> KeywordEntry:
        entry = KeywordEntry(
            phrase=phrase,
            boost=self.default_boost if boost is None else boost,
            threshold=self.default_threshold if threshold is None else threshold,
            label=label,
        )
        self._entries[entry.phrase] = entry
        return entry

    def remove(self, phrase: str) -> bool:
        key = validate_phrase(phrase)
        return self._entries.pop(key, None) is not None

    def list(self) -> list[KeywordEntry]:
        return [self._entries[key] for key in sorted(self._entries)]

    def export_text(self) -> str:
        lines = [entry.format_line() for entry in self.list()]
        return "\n".join(lines) + ("\n" if lines else "")

    def export_file(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.export_text(), encoding="utf-8")
        return target

    @classmethod
    def parse_text(cls, text: str, **kwargs) -> "KeywordAuthoring":
        authoring = cls(**kwargs)
        for raw in str(text or "").splitlines():
            line = raw.strip()
            if not line or line.startswith("//") or line.startswith(";"):
                continue
            entry = parse_keyword_line(line)
            authoring._entries[entry.phrase] = entry
        return authoring

    @classmethod
    def from_file(cls, path: str | Path, **kwargs) -> "KeywordAuthoring":
        return cls.parse_text(Path(path).read_text(encoding="utf-8"), **kwargs)


def pcm16_to_float_samples(pcm: bytes) -> list[float]:
    """Stdlib conversion of little-endian PCM16 bytes to [-1, 1] floats."""
    count = len(pcm) // 2
    if count <= 0:
        return []
    out = []
    # struct decode keeps us numpy-free at this layer.
    import struct

    for (value,) in struct.iter_unpack("<h", pcm[: count * 2]):
        out.append(value / 32768.0)
    return out


class SherpaSttEngine:
    """sherpa-onnx offline recognizer + keyword spotter behind a lazy import."""

    def __init__(
        self,
        *,
        model_dir: str | Path = "",
        keywords: KeywordAuthoring | None = None,
        sample_rate: int = 16000,
        bus: TopicBus | None = None,
        recognizer_fn=None,
        kws_fn=None,
    ) -> None:
        self.model_dir = str(model_dir or "")
        self.keywords = keywords or KeywordAuthoring()
        self.sample_rate = int(sample_rate)
        self.bus = bus or default_bus()
        self._recognizer_fn = recognizer_fn
        self._kws_fn = kws_fn
        self._recognizer = None
        self._kws = None

    # -- lazy inference construction --------------------------------------

    def _build_recognizer(self):
        if self._recognizer is not None:
            return self._recognizer
        if self._recognizer_fn is not None:
            self._recognizer = self._recognizer_fn(self)
            return self._recognizer
        try:
            import sherpa_onnx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(STT_EXTRA_HINT) from exc
        if not self.model_dir:
            raise RuntimeError(
                "stt_model_dir is not configured — set it via "
                "`agents-ears config --set stt_model_dir <path>`")
        model = Path(self.model_dir)
        tokens = model / "tokens.txt"
        encoder = model / "encoder.onnx"
        decoder = model / "decoder.onnx"
        joiner = model / "joiner.onnx"
        for required in (tokens, encoder, decoder, joiner):
            if not required.is_file():
                raise RuntimeError(f"sherpa model file missing: {required}")
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder), decoder=str(decoder), joiner=str(joiner),
            tokens=str(tokens), num_threads=2, sample_rate=self.sample_rate,
            feature_dim=80, decoding_method="greedy_search",
        )
        return self._recognizer

    def _build_kws(self):
        if self._kws is not None:
            return self._kws
        if self._kws_fn is not None:
            self._kws = self._kws_fn(self)
            return self._kws
        try:
            import sherpa_onnx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(STT_EXTRA_HINT) from exc
        if not self.model_dir:
            raise RuntimeError("stt_model_dir is not configured for keyword spotting")
        model = Path(self.model_dir)
        keywords_file = model / "keywords.txt"
        if not keywords_file.is_file():
            keywords_file = self.keywords.export_file(model / "keywords.txt")
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=str(model / "tokens.txt"),
            encoder=str(model / "encoder.onnx"),
            decoder=str(model / "decoder.onnx"),
            joiner=str(model / "joiner.onnx"),
            keywords_file=str(keywords_file),
            num_threads=2,
        )
        return self._kws

    # -- event helpers ------------------------------------------------------

    def _emit_state(self, state: str, detail: str = "") -> None:
        self.bus.publish(VoiceStateEvent(
            state=state, backend="sherpa-onnx", detail=detail, ts=time.time()))

    def _emit_delta(self, text: str, *, final: bool, source: str,
                    keyword: str = "") -> None:
        self.bus.publish(TranscriptDeltaEvent(
            text=text, final=final, source=source, keyword=keyword, ts=time.time()))

    # -- transcription surface ----------------------------------------------

    def transcribe_wav(self, path: str | Path) -> dict:
        frame = read_wav_frames(path)
        return self.transcribe_pcm16(
            frame.pcm, frame.sample_rate, source=f"file:{Path(path).name}")

    def transcribe_pcm16(self, pcm: bytes, sample_rate: int,
                         *, source: str = "mic") -> dict:
        self._emit_state("transcribing", detail=source)
        try:
            recognizer = self._build_recognizer()
            samples = pcm16_to_float_samples(pcm)
            if hasattr(recognizer, "create_stream"):
                stream = recognizer.create_stream()
                stream.accept_waveform(sample_rate, samples)
                recognizer.decode_stream(stream)
                result = stream.result
                text = str(getattr(result, "text", result) or "").strip()
            elif callable(recognizer):
                text = str(recognizer(samples, sample_rate) or "").strip()
            else:
                raise RuntimeError(
                    "recognizer_fn must return a sherpa-like recognizer or a callable")
        finally:
            self._emit_state("idle")
        if text:
            self._emit_delta(text, final=True, source=source)
        return {"ok": True, "text": text, "source": source, "backend": "sherpa-onnx"}

    def spot_keywords_pcm16(self, pcm: bytes, sample_rate: int,
                            *, source: str = "mic") -> list[str]:
        self._emit_state("listening", detail=source)
        kws = self._build_kws()
        samples = pcm16_to_float_samples(pcm)
        detected: list[str] = []
        if hasattr(kws, "create_stream"):
            stream = kws.create_stream()
            stream.accept_waveform(sample_rate, samples)
            while kws.is_ready(stream):
                kws.decode_stream(stream)
                result = str(getattr(stream, "result", "") or "")
                if result:
                    detected.append(result)
        elif callable(kws):
            found = kws(samples, sample_rate)
            detected = [str(x) for x in (found or [])]
        else:
            raise RuntimeError(
                "kws_fn must return a sherpa-like keyword spotter or a callable")
        for keyword in detected:
            self._emit_state("wake", detail=keyword)
            self._emit_delta(keyword, final=True, source=source, keyword=keyword)
        return detected
