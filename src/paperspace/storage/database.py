"""
SQLite storage untuk metadata paper.

Schema:
  papers       — metadata utama (id, title, abstract, authors, dll.)
  papers_fts   — FTS5 virtual table untuk full-text search
  citations    — edge list untuk citation graph

Menggunakan SQLite FTS5 built-in untuk keyword search yang cepat.
"""
from __future__ import annotations

import sqlite3
import json
from pathlib import Path
from loguru import logger


CREATE_PAPERS = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id        TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    abstract        TEXT,
    authors         TEXT,           -- JSON array of strings
    categories      TEXT,           -- JSON array of strings
    published_at    TEXT,
    url             TEXT,
    pdf_url         TEXT,
    venue           TEXT,
    citation_count  INTEGER DEFAULT 0,
    source          TEXT,
    ingested_at     TEXT DEFAULT (datetime('now')),
    embedded        INTEGER DEFAULT 0   -- flag: sudah di-embed atau belum
);
"""

CREATE_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts
USING fts5(paper_id UNINDEXED, title, abstract, content='papers', content_rowid='rowid');
"""

CREATE_CITATIONS = """
CREATE TABLE IF NOT EXISTS citations (
    source_id   TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    PRIMARY KEY (source_id, target_id)
);
"""


class Database:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._setup()
        logger.info(f"Database ready: {self.db_path}")

    def _setup(self):
        cur = self._conn.cursor()
        cur.executescript(CREATE_PAPERS + CREATE_FTS + CREATE_CITATIONS)
        self._conn.commit()

    def insert_paper(self, paper: dict) -> bool:
        """Insert satu paper. Return True jika baru, False jika sudah ada."""
        sql = """
        INSERT OR IGNORE INTO papers
            (paper_id, title, abstract, authors, categories, published_at,
             url, pdf_url, venue, citation_count, source)
        VALUES
            (:paper_id, :title, :abstract, :authors, :categories, :published_at,
             :url, :pdf_url, :venue, :citation_count, :source)
        """
        row = {**paper}
        row["authors"] = json.dumps(paper.get("authors", []))
        row["categories"] = json.dumps(paper.get("categories", []))
        row.setdefault("venue", "")
        row.setdefault("citation_count", 0)

        cur = self._conn.cursor()
        cur.execute(sql, row)
        self._conn.commit()
        return cur.rowcount > 0

    def insert_papers(self, papers: list[dict]) -> int:
        """Batch insert. Return jumlah paper baru."""
        return sum(self.insert_paper(p) for p in papers)

    def mark_embedded(self, paper_ids: list[str]):
        """Tandai paper sebagai sudah di-embed."""
        self._conn.executemany(
            "UPDATE papers SET embedded = 1 WHERE paper_id = ?",
            [(pid,) for pid in paper_ids]
        )
        self._conn.commit()

    def get_unembedded(self, limit: int = 500) -> list[dict]:
        """Ambil paper yang belum di-embed."""
        cur = self._conn.execute(
            "SELECT * FROM papers WHERE embedded = 0 LIMIT ?", (limit,)
        )
        return [dict(row) for row in cur.fetchall()]

    def keyword_search(self, query: str, limit: int = 20) -> list[dict]:
        """Full-text search via SQLite FTS5."""
        cur = self._conn.execute(
            """SELECT p.*, rank FROM papers p
               JOIN papers_fts f ON p.paper_id = f.paper_id
               WHERE papers_fts MATCH ? ORDER BY rank LIMIT ?""",
            (query, limit)
        )
        return [dict(row) for row in cur.fetchall()]

    def get_all(self, limit: int = 10_000) -> list[dict]:
        cur = self._conn.execute(
            "SELECT * FROM papers ORDER BY published_at DESC LIMIT ?", (limit,)
        )
        return [dict(row) for row in cur.fetchall()]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def close(self):
        self._conn.close()
