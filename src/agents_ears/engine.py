"""sherpa-onnx engine wrappers — KWS, streaming ASR, offline ASR, VAD.

Ported from the measured spike (agents-sandbox/voice-spike, 2026-12-12):
- KWS: fp32 gigaspeech-3.3M pack — the -mobile int8-only encoder hits an
  onnxruntime Reshape bug on Windows. Keywords are BPE-decomposed lines
  (e.g. '▁HE Y ▁K LA N K ER'), not words.
- ASR: streaming zipformer-en-2023-06-26; offline whisper-tiny as the
  batch lane.
- VAD: silero_vad.onnx.

Everything lazily imports sherpa_onnx and numpy so the CLI answers
honestly on a host without the engine installed.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

SAMPLE_RATE = 16000


def _silence_16k(seconds: float) -> "np.ndarray":
    import numpy as np

    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def engine_available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401

        return True
    except ImportError:
        return False


def read_wav_16k(path: Path) -> np.ndarray:
    """Read a wav into float32 mono 16kHz (resamples via numpy when needed).

    PCM wavs decode via stdlib `wave`; soundfile is only needed for
    float/other exotic encodings.
    """
    import numpy as np

    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            width = w.getsampwidth()
            raw = w.readframes(w.getnframes())
            channels = w.getnchannels()
        if width == 2:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif width == 4:
            samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif width == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise wave.Error(f"unsupported sample width {width}")
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
    except (wave.Error, EOFError):
        import soundfile as sf

        samples, sr = sf.read(str(path), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
    return resample_16k(samples, sr)


def resample_16k(samples: np.ndarray, sr: int) -> np.ndarray:
    import numpy as np

    if sr == SAMPLE_RATE:
        return samples.astype(np.float32)
    n = int(len(samples) * SAMPLE_RATE / sr)
    return np.interp(
        np.linspace(0, len(samples), n), np.arange(len(samples)), samples
    ).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _model_files(root: Path, sub: str, pattern: str) -> Optional[Path]:
    d = root / sub
    if not d.is_dir():
        return None
    hits = sorted(d.glob(pattern))
    return hits[0] if hits else None


def _pick_model(root: Path, sub: str, stem: str) -> Optional[Path]:
    """Pick <stem>.onnx preferring fp32; fall back to any <stem>*.onnx.

    The fp32 variants are deliberately preferred — the int8-only mobile
    encoder dies on an ORT Reshape bug on Windows (spike, 2026-12-12).
    """
    d = root / sub
    if not d.is_dir():
        return None
    exact = d / f"{stem}.onnx"
    if exact.is_file():
        return exact
    hits = sorted(d.glob(f"{stem}*.onnx"))
    return hits[0] if hits else None


class KwsEngine:
    """Keyword spotter over the gigaspeech-3.3M streaming pack."""

    def __init__(self, models_dir: Path, keywords_file: Path, num_threads: int = 4) -> None:
        import sherpa_onnx

        encoder = _pick_model(models_dir, "kws", "encoder")
        decoder = _pick_model(models_dir, "kws", "decoder")
        joiner = _pick_model(models_dir, "kws", "joiner")
        tokens = _model_files(models_dir, "kws", "tokens.txt")
        missing = [n for n, p in (("encoder", encoder), ("decoder", decoder), ("joiner", joiner), ("tokens", tokens)) if p is None]
        if missing:
            raise FileNotFoundError(f"kws model files missing under {models_dir}/kws: {missing}")
        self._kws = sherpa_onnx.KeywordSpotter(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            keywords_file=str(keywords_file),
            num_threads=num_threads,
        )

    def spot(self, samples: np.ndarray) -> List[str]:
        """Feed a 16kHz mono waveform; return matched keyword strings."""
        stream = self._kws.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.accept_waveform(SAMPLE_RATE, _silence_16k(0.66))
        stream.input_finished()
        hits: List[str] = []
        while self._kws.is_ready(stream):
            self._kws.decode_stream(stream)
            result = self._kws.get_result(stream)
            if result:
                hits.append(result)
                self._kws.reset_stream(stream)
        return hits

    def spot_chunks(self, chunks: Iterator[np.ndarray], on_hit: Optional[Callable[[str], None]] = None) -> List[str]:
        """Streaming form: feed chunks, decode as ready, fire on_hit."""
        stream = self._kws.create_stream()
        hits: List[str] = []
        for chunk in chunks:
            stream.accept_waveform(SAMPLE_RATE, chunk)
            while self._kws.is_ready(stream):
                self._kws.decode_stream(stream)
                result = self._kws.get_result(stream)
                if result:
                    hits.append(result)
                    if on_hit:
                        on_hit(result)
                    self._kws.reset_stream(stream)
        return hits


class StreamingAsr:
    """Streaming zipformer ASR — the live lane (KWS -> VAD -> this)."""

    def __init__(self, models_dir: Path, num_threads: int = 4) -> None:
        import sherpa_onnx

        encoder = _pick_model(models_dir, "asr-streaming", "encoder")
        decoder = _pick_model(models_dir, "asr-streaming", "decoder")
        joiner = _pick_model(models_dir, "asr-streaming", "joiner")
        tokens = _model_files(models_dir, "asr-streaming", "tokens.txt")
        missing = [n for n, p in (("encoder", encoder), ("decoder", decoder), ("joiner", joiner), ("tokens", tokens)) if p is None]
        if missing:
            raise FileNotFoundError(f"asr-streaming model files missing under {models_dir}/asr-streaming: {missing}")
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            decoding_method="greedy_search",
        )

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self._rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.accept_waveform(SAMPLE_RATE, _silence_16k(0.5))
        stream.input_finished()
        while self._rec.is_ready(stream):
            self._rec.decode_stream(stream)
        return self._rec.get_result(stream).strip()

    def new_stream(self):
        return _AsrStream(self._rec)


class _AsrStream:
    """Incremental decode handle — accept chunks, read deltas."""

    def __init__(self, rec) -> None:
        self._rec = rec
        self._stream = rec.create_stream()
        self._seen = ""

    def accept(self, chunk: np.ndarray) -> str:
        """Feed a chunk; return the newly-recognized suffix."""
        self._stream.accept_waveform(SAMPLE_RATE, chunk)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = self._rec.get_result(self._stream).strip()
        delta = text[len(self._seen):] if text.startswith(self._seen) else text
        self._seen = text
        return delta

    def finish(self) -> str:
        self._stream.accept_waveform(SAMPLE_RATE, _silence_16k(0.5))
        self._stream.input_finished()
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        return self._rec.get_result(self._stream).strip()


class OfflineAsr:
    """Offline whisper-tiny — batch lane for recorded wavs."""

    def __init__(self, models_dir: Path, num_threads: int = 4) -> None:
        import sherpa_onnx

        d = models_dir / "asr-offline"
        enc = _model_files(models_dir, "asr-offline", "*encoder*.onnx")
        dec = _model_files(models_dir, "asr-offline", "*decoder*.onnx")
        tokens = _model_files(models_dir, "asr-offline", "*tokens*.txt")
        missing = [n for n, p in (("encoder", enc), ("decoder", dec), ("tokens", tokens)) if p is None]
        if missing:
            raise FileNotFoundError(f"asr-offline model files missing under {d}: {missing}")
        self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(enc),
            decoder=str(dec),
            tokens=str(tokens),
            num_threads=num_threads,
        )

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self._rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._rec.decode_stream(stream)
        return stream.result.text.strip()


class EurekaAsr:
    """eureka --ear lane — Qwen3-ASR over llb-serve's OpenAI-compat HTTP
    surface (POST /v1/audio/transcriptions). Batch only: streaming ASR,
    VAD and KWS stay on sherpa. Shares the OfflineAsr interface —
    transcribe(samples) -> text.
    """

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        base = (base_url or "").strip().rstrip("/")
        if not base:
            raise FileNotFoundError(
                "eureka backend selected but no eureka_url configured "
                "(agents-ears config eureka_url=<llb-serve --ear url>)"
            )
        self._url = base + "/v1/audio/transcriptions"
        self._timeout = timeout

    def transcribe(self, samples: np.ndarray) -> str:
        import io

        import numpy as np

        wav = io.BytesIO()
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        return self._post(wav.getvalue(), "speech.wav", "audio/wav")

    def transcribe_file(self, path: Path) -> str:
        """Upload an audio file as-is — the engine decodes or refuses loudly.

        Needed for non-wav inputs (e.g. MediaRecorder webm/opus blobs) where
        local decoding isn't available.
        """
        import mimetypes

        path = Path(path)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return self._post(path.read_bytes(), path.name or "audio", ctype)

    def _post(self, payload: bytes, filename: str, ctype: str) -> str:
        import json
        import urllib.request
        import uuid

        boundary = uuid.uuid4().hex
        body = b"".join(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
                f"Content-Type: {ctype}\r\n\r\n".encode(),
                payload,
                b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
        )
        req = urllib.request.Request(
            self._url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = json.loads(resp.read() or b"{}")
        if "text" not in data:
            raise RuntimeError(f"eureka ASR reply missing 'text': {str(data)[:200]}")
        return str(data.get("text") or "").strip()


class Vad:
    """silero VAD segmenter — speech boundaries for the listen lane."""

    def __init__(self, models_dir: Path) -> None:
        import sherpa_onnx

        vad = _model_files(models_dir, "vad", "silero_vad.onnx")
        if vad is None:
            raise FileNotFoundError(f"silero_vad.onnx missing under {models_dir}/vad")
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(vad)
        cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.min_speech_duration = 0.25
        cfg.silero_vad.min_silence_duration = 0.5
        cfg.silero_vad.max_speech_duration = 20.0
        cfg.silero_vad.window_size = 512
        cfg.sample_rate = SAMPLE_RATE
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)

    def feed(self, chunk: np.ndarray) -> None:
        self._vad.accept_waveform(chunk)

    def segments(self) -> Iterator[Tuple[float, float, np.ndarray]]:
        """Yield (start_s, end_s, samples) for each finished utterance."""
        while not self._vad.empty():
            seg = self._vad.front  # property, not a method — () calls the SpeechSegment
            yield seg.start / SAMPLE_RATE, (seg.start + len(seg.samples)) / SAMPLE_RATE, seg.samples
            self._vad.pop()

    def flush(self) -> None:
        self._vad.flush()


class SpeakerEmbedder:
    """wespeaker/3dspeaker embedding extractor — generic voice vectors.

    The model knows no names: it maps an utterance to a vector so
    utterances from the same voice cluster together. Enrollment/naming is
    a separate concern; diarization only clusters.
    """

    def __init__(self, models_dir: Path, num_threads: int = 4) -> None:
        import sherpa_onnx

        model = _model_files(models_dir, "speaker", "*.onnx")
        if model is None:
            raise FileNotFoundError(
                f"speaker embedding model missing under {models_dir}/speaker "
                "(agents-ears models fetch speaker)"
            )
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model), num_threads=num_threads
        )
        self._ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def embed(self, samples: np.ndarray) -> "np.ndarray":
        """L2-normalized embedding for a 16kHz mono utterance."""
        import numpy as np

        stream = self._ex.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        if not self._ex.is_ready(stream):
            raise RuntimeError("speaker embedder stream not ready — segment too short?")
        emb = np.asarray(self._ex.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 0 else emb


def probe(models_dir: Optional[Path]) -> dict:
    """Honest capability probe — what an ears status reports."""
    out = {
        "engine": engine_available(),
        "models_dir": str(models_dir) if models_dir else "",
        "kws": False,
        "asr_streaming": False,
        "asr_offline": False,
        "vad": False,
        "speaker": False,
        "capture": False,
    }
    try:
        import pyaudiowpatch  # noqa: F401

        out["capture"] = True
    except ImportError:
        pass
    if not engine_available() or models_dir is None or not models_dir.is_dir():
        return out
    out["kws"] = _pick_model(models_dir, "kws", "encoder") is not None
    out["asr_streaming"] = _pick_model(models_dir, "asr-streaming", "encoder") is not None
    out["asr_offline"] = _model_files(models_dir, "asr-offline", "*encoder*.onnx") is not None
    out["vad"] = _model_files(models_dir, "vad", "silero_vad.onnx") is not None
    out["speaker"] = _model_files(models_dir, "speaker", "*.onnx") is not None
    return out
