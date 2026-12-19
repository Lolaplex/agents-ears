"""Screen OCR hook for agents-ears.

Wraps the optional ``rapidocr-onnxruntime`` extra behind a lazy import;
an injectable ``engine_fn`` keeps tests deterministic. Emits
``screen.ocr`` events on the topic bus.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .topics import ScreenOcrEvent, TopicBus, default_bus

OCR_EXTRA_HINT = (
    "screen OCR requires the ocr extra: "
    "pip install agents-ears[ocr]"
)


@dataclass
class OcrResult:
    text: str
    lines: list = field(default_factory=list)
    boxes: int = 0
    image_path: str = ""
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "lines": list(self.lines),
            "boxes": self.boxes,
            "image_path": self.image_path,
            "elapsed_s": self.elapsed_s,
        }


class OcrHook:
    """Lazy rapidocr engine with event emission."""

    def __init__(self, *, bus: TopicBus | None = None, engine_fn=None) -> None:
        self.bus = bus or default_bus()
        self._engine_fn = engine_fn
        self._engine = None

    def _build_engine(self):
        if self._engine is not None:
            return self._engine
        if self._engine_fn is not None:
            self._engine = self._engine_fn()
            return self._engine
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError(OCR_EXTRA_HINT) from exc
        self._engine = RapidOCR()
        return self._engine

    def run(self, image_path: str | Path) -> OcrResult:
        target = Path(image_path)
        if not target.is_file():
            raise FileNotFoundError(f"image not found: {target}")
        engine = self._build_engine()
        started = time.time()
        if callable(engine) and not hasattr(engine, "__call__"):
            raise RuntimeError("engine_fn must return a callable OCR engine")
        output = engine(str(target))
        elapsed = time.time() - started
        lines: list[str] = []
        # rapidocr returns (result, elapse) where result rows are [box, text, score]
        rows = output[0] if isinstance(output, tuple) else output
        for row in rows or []:
            try:
                lines.append(str(row[1]))
            except (TypeError, IndexError):
                lines.append(str(row))
        text = "\n".join(line for line in lines if line.strip())
        result = OcrResult(
            text=text,
            lines=lines,
            boxes=len(lines),
            image_path=str(target),
            elapsed_s=round(elapsed, 4),
        )
        self.bus.publish(ScreenOcrEvent(
            text=text, source="screen", image_path=str(target),
            boxes=len(lines), ts=time.time(),
        ))
        return result
