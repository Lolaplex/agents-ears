from __future__ import annotations

from agents_ears.index import TranscriptIndex


def test_add_and_search_transcripts():
    index = TranscriptIndex()
    try:
        index.add_transcript("deployment failed with timeout error", source="mic")
        index.add_transcript("lunch break plans", source="loopback")
        index.add_ocr_frame("error dialog on screen", image_path="shot.png")
        rows = index.search("error")
        kinds = sorted(r["kind"] for r in rows)
        assert kinds == ["ocr", "transcript"]
        hit = [r for r in rows if r["kind"] == "transcript"][0]
        assert "timeout" in hit["text"]
        assert hit["source"] == "mic"
    finally:
        index.close()


def test_search_excludes_nonmatching():
    index = TranscriptIndex()
    try:
        index.add_transcript("deployment failed")
        rows = index.search("unrelatedzebra")
        assert rows == []
    finally:
        index.close()


def test_search_empty_query():
    index = TranscriptIndex()
    try:
        index.add_transcript("anything")
        assert index.search("") == []
        assert index.search("   ") == []
    finally:
        index.close()


def test_search_bad_query_never_raises():
    index = TranscriptIndex()
    try:
        index.add_transcript("anything")
        assert index.search('"unclosed') == []
    finally:
        index.close()


def test_counts_and_vec_flag():
    index = TranscriptIndex()
    try:
        index.add_transcript("one")
        index.add_ocr_frame("two")
        counts = index.counts()
        assert counts["transcripts"] == 1
        assert counts["ocr_frames"] == 1
        assert isinstance(counts["vec_enabled"], bool)
    finally:
        index.close()


def test_close_idempotent():
    index = TranscriptIndex()
    index.close()
    index.close()


def test_ranking_relevance_first():
    index = TranscriptIndex()
    try:
        index.add_transcript("timeout timeout timeout everywhere")
        index.add_transcript("a single timeout mention in a longer meeting note")
        rows = index.search("timeout")
        assert len(rows) == 2
        assert rows[0]["rank"] <= rows[1]["rank"]
    finally:
        index.close()
