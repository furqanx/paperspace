"""
ChromaDB vector store untuk semantic search dan UMAP visualization.

Satu collection "papers" menyimpan:
- embedding vector
- metadata (paper_id, title, published_at, categories, source)
- document text (abstract) untuk inspeksi
"""
from __future__ import annotations

from pathlib import Path
from loguru import logger

import chromadb
from chromadb.config import Settings


class VectorStore:
    COLLECTION_NAME = "papers"

    def __init__(self, persist_dir: str | Path):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"VectorStore ready: {self.persist_dir} ({self.count()} vectors)")

    def add(self, paper_ids: list[str], embeddings: list[list[float]],
            documents: list[str], metadatas: list[dict]):
        """Tambahkan embeddings ke ChromaDB."""
        # ChromaDB tidak support upsert list — split jadi chunk kecil
        chunk = 512
        for i in range(0, len(paper_ids), chunk):
            self._col.upsert(
                ids=paper_ids[i:i+chunk],
                embeddings=embeddings[i:i+chunk],
                documents=documents[i:i+chunk],
                metadatas=metadatas[i:i+chunk],
            )
        logger.info(f"Upserted {len(paper_ids)} vectors")

    def query(self, query_embedding: list[float], n_results: int = 20) -> list[dict]:
        """Semantic search — return paper_id + distance."""
        results = self._col.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["metadatas", "distances", "documents"],
        )
        hits = []
        for pid, meta, dist, doc in zip(
            results["ids"][0],
            results["metadatas"][0],
            results["distances"][0],
            results["documents"][0],
        ):
            hits.append({"paper_id": pid, "score": 1 - dist, "abstract": doc, **meta})
        return hits

    def get_all_embeddings(self) -> tuple[list[str], list[list[float]], list[dict]]:
        """Ambil semua embedding untuk UMAP (hati-hati memori untuk >100k)."""
        result = self._col.get(include=["embeddings", "metadatas"])
        return result["ids"], result["embeddings"], result["metadatas"]

    def count(self) -> int:
        return self._col.count()
