"""
Hybrid search — menggabungkan FTS5 keyword search dan vector semantic search.

Strategi: Reciprocal Rank Fusion (RRF)
  - Jalankan keyword search → rank list A
  - Jalankan semantic search → rank list B
  - Gabungkan dengan RRF score = sum(1 / (k + rank_i))
  - Sort hasil gabungan

Hasilnya lebih baik dari salah satu pendekatan saja.
"""
from __future__ import annotations

from paperspace.storage.database import Database
from paperspace.storage.vector_store import VectorStore
from paperspace.embed.embedder import Embedder
from loguru import logger


RRF_K = 60   # konstanta RRF standar (Cormack et al., 2009)


class Searcher:
    def __init__(self, db: Database, vector_store: VectorStore, embedder: Embedder):
        self.db = db
        self.vs = vector_store
        self.embedder = embedder

    def search(self, query: str, n: int = 20,
               mode: str = "hybrid") -> list[dict]:
        """
        Cari paper berdasarkan query.

        Args:
            query: teks query bebas
            n:     jumlah hasil
            mode:  "hybrid" | "semantic" | "keyword"

        Returns:
            list[dict] paper, diurutkan berdasarkan relevansi
        """
        if mode == "keyword":
            return self.db.keyword_search(query, limit=n)

        if mode == "semantic":
            qvec = self.embedder.encode_single(query)
            return self.vs.query(qvec, n_results=n)

        # Hybrid: RRF
        return self._hybrid_rrf(query, n)

    def _hybrid_rrf(self, query: str, n: int) -> list[dict]:
        """Reciprocal Rank Fusion atas keyword + semantic results."""
        # Keyword results
        kw_results = self.db.keyword_search(query, limit=n * 2)
        kw_ranks = {r["paper_id"]: i for i, r in enumerate(kw_results)}

        # Semantic results
        qvec = self.embedder.encode_single(query)
        sem_results = self.vs.query(qvec, n_results=n * 2)
        sem_ranks = {r["paper_id"]: i for i, r in enumerate(sem_results)}
        sem_meta = {r["paper_id"]: r for r in sem_results}

        # Collect all candidates
        all_ids = set(kw_ranks) | set(sem_ranks)
        scores = {}
        for pid in all_ids:
            rrf = 0.0
            if pid in kw_ranks:
                rrf += 1.0 / (RRF_K + kw_ranks[pid])
            if pid in sem_ranks:
                rrf += 1.0 / (RRF_K + sem_ranks[pid])
            scores[pid] = rrf

        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)[:n]

        # Build result list
        results = []
        for pid in sorted_ids:
            if pid in sem_meta:
                r = {**sem_meta[pid], "rrf_score": scores[pid]}
            else:
                # Fallback ke keyword result
                kw = next((r for r in kw_results if r["paper_id"] == pid), {})
                r = {**kw, "rrf_score": scores[pid]}
            results.append(r)

        return results
