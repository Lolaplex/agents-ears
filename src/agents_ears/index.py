"""SQLite FTS5 transcript + OCR index for agents-ears.

Lives at ``<host>/users/<owner>/ears_index.db`` (``AGENTS_EARS_INDEX`` overrides).
Detects the optional ``sqlite-vec`` extension when installed and exposes
an ``extension_hook`` for embedding columns later — FTS5 keyword search
works with zero extras.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from .config import index_file


def sqlite_vec_available() -> bool:
    try:
        import sqlite_vec  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


class TranscriptIndex:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else index_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.vec_enabled = False
        self._init_schema()
        self._try_load_vec()

    def _init_schema(self) -> None:
        with self._lock:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS transcripts(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'mic',
                    keyword TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ocr_frames(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    image_path TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL
                );
                """
            )
            # FTS5 external-content tables; created once, rebuilt on demand.
            self._db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS transcripts_fts"
                " USING fts5(text, content='transcripts', content_rowid='id')"
            )
            self._db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS ocr_fts"
                " USING fts5(text, content='ocr_frames', content_rowid='id')"
            )
            self._db.executescript(
                """
                CREATE TRIGGER IF NOT EXISTS transcripts_ai AFTER INSERT ON transcripts
                BEGIN
                    INSERT INTO transcripts_fts(rowid, text) VALUES (new.id, new.text);
                END;
                CREATE TRIGGER IF NOT EXISTS ocr_ai AFTER INSERT ON ocr_frames
                BEGIN
                    INSERT INTO ocr_fts(rowid, text) VALUES (new.id, new.text);
                END;
                """
            )
            self._db.commit()

    def _try_load_vec(self) -> None:
        if not sqlite_vec_available():
            return
        try:
            import sqlite_vec  # type: ignore

            self._db.enable_load_extension(True)
            sqlite_vec.load(self._db)
            self._db.enable_load_extension(False)
            self.vec_enabled = True
        except Exception:  # noqa: BLE001 - vec stays optional, FTS still works
            self.vec_enabled = False

    def add_transcript(self, text: str, *, source: str = "mic",
                       keyword: str = "", ts: float | None = None) -> int:
        stamp = time.time() if ts is None else float(ts)
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO transcripts(ts, source, keyword, text) VALUES(?,?,?,?)",
                (stamp, str(source), str(keyword or ""), str(text)),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def add_ocr_frame(self, text: str, *, image_path: str = "",
                      ts: float | None = None) -> int:
        stamp = time.time() if ts is None else float(ts)
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO ocr_frames(ts, image_path, text) VALUES(?,?,?)",
                (stamp, str(image_path or ""), str(text)),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def search(self, query: str, *, limit: int = 20) -> list[dict]:
        """FTS5 search across transcripts and ocr_frames, ranked by bm25."""
        text = str(query or "").strip()
        if not text:
            return []
        rows: list[dict] = []
        with self._lock:
            try:
                for rowid, rank in self._db.execute(
                    "SELECT rowid, bm25(transcripts_fts) FROM transcripts_fts"
                    " WHERE transcripts_fts MATCH ? ORDER BY bm25(transcripts_fts)"
                    " LIMIT ?", (text, int(limit)),
                ):
                    row = self._db.execute(
                        "SELECT ts, source, keyword, text FROM transcripts WHERE id=?",
                        (rowid,),
                    ).fetchone()
                    if row:
                        rows.append({
                            "kind": "transcript", "ts": row[0], "source": row[1],
                            "keyword": row[2], "text": row[3], "rank": rank,
                        })
                for rowid, rank in self._db.execute(
                    "SELECT rowid, bm25(ocr_fts) FROM ocr_fts"
                    " WHERE ocr_fts MATCH ? ORDER BY bm25(ocr_fts)"
                    " LIMIT ?", (text, int(limit)),
                ):
                    row = self._db.execute(
                        "SELECT ts, image_path, text FROM ocr_frames WHERE id=?",
                        (rowid,),
                    ).fetchone()
                    if row:
                        rows.append({
                            "kind": "ocr", "ts": row[0], "image_path": row[1],
                            "text": row[2], "rank": rank,
                        })
            except sqlite3.OperationalError:
                return []
        rows.sort(key=lambda r: r["rank"])
        return rows[: int(limit)]

    def counts(self) -> dict:
        with self._lock:
            transcripts = self._db.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]
            ocr = self._db.execute("SELECT COUNT(*) FROM ocr_frames").fetchone()[0]
        return {"transcripts": transcripts, "ocr_frames": ocr,
                "vec_enabled": self.vec_enabled}

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except sqlite3.Error:
                pass
