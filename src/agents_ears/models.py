"""Model pack registry — `agents-ears models list|fetch` for one-command setup.

Each pack lands under ``models_dir/<name>`` with the shape engine.py
probes for (``_pick_model``/``_model_files``). Single-file packs download
the .onnx directly; archive packs are tar.bz2 unpacked and flattened to
the canonical subdir. URLs are the upstream sherpa-onnx release assets —
no republishing, no implicit latest; a pack entry is a pinned asset name.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

_GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

PACKS = {
    "kws": {
        "url": f"{_GH}/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
        "kind": "tarbz2",
        "note": "wake-word spotter (fp32 — the -mobile int8 encoder dies on an ORT Reshape bug on Windows)",
    },
    "asr-streaming": {
        "url": f"{_GH}/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        "kind": "tarbz2",
        "note": "online recognizer for the live lane",
    },
    "asr-offline": {
        "url": f"{_GH}/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2",
        "kind": "tarbz2",
        "note": "batch whisper — the VAD utterance lane",
    },
    "vad": {
        "url": f"{_GH}/asr-models/silero_vad.onnx",
        "kind": "file",
        "dest": "silero_vad.onnx",
        "note": "speech segmenter (also powers speaker.diarize boundaries)",
    },
    "speaker": {
        "url": f"{_GH}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
        "kind": "file",
        "dest": "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "note": "generic speaker embeddings (voxceleb, length-normalized) — clusters SPEAKER_1/2/…; no enrollment, no custom voice",
    },
}

_REQUIRED = {
    "kws": ("encoder", "decoder", "joiner", "tokens.txt"),
    "asr-streaming": ("encoder", "decoder", "joiner", "tokens.txt"),
    "asr-offline": ("*encoder*.onnx", "*decoder*.onnx", "*tokens*.txt"),
    "vad": ("silero_vad.onnx",),
    "speaker": ("*.onnx",),
}


def _present(dest: Path, name: str) -> bool:
    d = dest / name
    if not d.is_dir():
        return False
    return all(any(d.glob(pat)) for pat in _REQUIRED[name])


def list_packs(models_dir: Path) -> dict:
    """name -> {present, note} — what `ears status` would resolve."""
    return {
        name: {"present": _present(models_dir, name), "note": p["note"]}
        for name, p in PACKS.items()
    }


def fetch(name: str, models_dir: Path) -> dict:
    if name not in PACKS:
        return {"ok": False, "error": f"unknown pack {name!r} — known: {sorted(PACKS)}"}
    p = PACKS[name]
    dest = models_dir / name
    if _present(models_dir, name):
        return {"ok": True, "pack": name, "already": True, "path": str(dest)}
    dest.mkdir(parents=True, exist_ok=True)
    tmp = models_dir / f".fetch-{name}"
    try:
        if p["kind"] == "file":
            target = dest / p["dest"]
            urllib.request.urlretrieve(p["url"], str(tmp))
            tmp.replace(target)
        else:
            urllib.request.urlretrieve(p["url"], str(tmp))
            with tarfile.open(tmp) as tf:
                tf.extractall(dest)
            tmp.unlink()
            _flatten(dest)
    except Exception as e:  # noqa: BLE001 — network/extract failure is the honest error
        try:
            tmp.unlink()
        except OSError:
            pass
        return {"ok": False, "pack": name, "error": f"{type(e).__name__}: {e}"}
    if not _present(models_dir, name):
        return {"ok": False, "pack": name, "error": f"fetched but {dest} lacks {_REQUIRED[name]}"}
    return {"ok": True, "pack": name, "path": str(dest)}


def _flatten(dest: Path) -> None:
    """tar.bz2 packs unpack into a nested <model-dir>/ — hoist contents up."""
    subs = [d for d in dest.iterdir() if d.is_dir()]
    files = [f for f in dest.iterdir() if f.is_file()]
    if len(subs) == 1 and not files:
        inner = subs[0]
        for f in inner.iterdir():
            f.rename(dest / f.name)
        inner.rmdir()
