"""Speaker diarization — VAD segments -> speaker embeddings -> clusters.

Labels are ``SPEAKER_1``, ``SPEAKER_2``, … in order of first appearance —
the embedding model is a generic voice vectorizer, it knows no names.
Greedy online clustering: each utterance joins the nearest centroid if
cosine similarity >= threshold, else starts a new cluster. Deterministic
in utterance order; a full agglomerative pass is a follow-up if
same-voice splits show up on real meetings.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .config import load_config
from .engine import SpeakerEmbedder, Vad, read_wav_16k

MIN_SEGMENT_S = 0.7  # embeddings on sub-second speech are noise
WINDOW_S = 4.0  # ~4s windows — 2s embeddings are content-confounded on TTS
THRESHOLD = 0.65  # cosine sim to join a cluster (wespeaker resnet34_LM)


def _windows(t0: float, t1: float, seg, window_s: float, min_s: float):
    """Split a VAD segment into <=window_s pieces at absolute times.

    VAD's min_silence merges back-to-back turns and long monologues into
    one segment; embeddings need bounded windows anyway.
    """
    import numpy as np

    n = len(seg)
    win = int(window_s * 16000)
    i = 0
    while i < n:
        j = min(i + win, n)
        if (j - i) / 16000 >= min_s:
            yield t0 + i / 16000, t0 + j / 16000, np.asarray(seg[i:j])
        i = j


def _cluster(embs, threshold: float):
    """Greedy online clustering over L2-normalized embeddings.

    Returns (labels, sims): nearest-centroid assignment when cosine
    similarity >= threshold, else a new cluster. Deterministic in order.
    """
    import numpy as np

    centroids, counts, labels, sims = [], [], [], []
    for emb in embs:
        best, best_sim = -1, threshold
        for k, c in enumerate(centroids):
            sim = float(np.dot(emb, c))
            if sim >= best_sim:
                best, best_sim = k, sim
        if best < 0:
            best = len(centroids)
            centroids.append(emb.copy())
            counts.append(1)
            sims.append(None)
        else:
            counts[best] += 1
            centroids[best] += (emb - centroids[best]) / counts[best]
            sims.append(round(best_sim, 3))
        labels.append(best)
    return labels, sims


def diarize_wav(
    wav: Path,
    threshold: float = THRESHOLD,
    window_s: float = WINDOW_S,
    min_segment_s: float = MIN_SEGMENT_S,
    models_dir: Optional[Path] = None,
) -> dict:
    """Segment a 16kHz wav and cluster speech windows into SPEAKER_N labels."""
    cfg = load_config()
    models = models_dir or cfg.models_path()
    if models is None:
        return {"ok": False, "error": "no models_dir configured (agents-ears config --models-dir)"}
    vad = Vad(models)
    embedder = SpeakerEmbedder(models, num_threads=cfg.num_threads)

    samples = read_wav_16k(Path(wav))
    feed = 16000  # feed 1s slices — same shape capture yields live
    for i in range(0, len(samples), feed):
        vad.feed(samples[i : i + feed])
    vad.flush()

    windows: List[dict] = []
    embs = []
    for t0, t1, seg in vad.segments():
        for w0, w1, wseg in _windows(t0, t1, seg, window_s, min_segment_s):
            windows.append({"t0": w0, "t1": w1})
            embs.append(embedder.embed(wseg))
    labels, sims = _cluster(embs, threshold)
    for w, k, sim in zip(windows, labels, sims):
        w["cluster"] = k
        w["similarity"] = sim

    rows: List[dict] = []
    for w in windows:
        if rows and rows[-1]["cluster"] == w["cluster"] and w["t0"] - rows[-1]["t1"] < 0.3:
            rows[-1]["t1"] = w["t1"]
            continue
        rows.append(dict(w))
    for r in rows:
        r["speaker"] = f"SPEAKER_{r.pop('cluster') + 1}"
        r["t0"], r["t1"] = round(r["t0"], 3), round(r["t1"], 3)
    return {
        "ok": True,
        "wav": str(wav),
        "speakers": len(set(labels)),
        "utterances": len(rows),
        "rows": rows,
    }
