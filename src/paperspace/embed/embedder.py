"""
Embedding engine menggunakan sentence-transformers.

Model default: allenai-specter2
  → dilatih khusus pada scientific paper citation pairs
  → embedding dimensi 768

Cara pakai:
    from paperspace.embed.embedder import Embedder
    emb = Embedder()
    vectors = emb.encode(["abstract 1", "abstract 2"])
"""
from __future__ import annotations

import numpy as np
from loguru import logger


class Embedder:
    def __init__(self, model_name: str = "allenai-specter2",
                 device: str = "cpu", batch_size: int = 32):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None   # lazy load — berat, load saat pertama dipakai

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Model loaded. Embedding dim: {self._model.get_sentence_embedding_dimension()}")

    def encode(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """
        Encode list of texts ke numpy array of shape (N, D).

        Args:
            texts: list teks (biasanya abstrak paper)
            show_progress: tampilkan progress bar

        Returns:
            np.ndarray shape (len(texts), embedding_dim)
        """
        self._load()
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2 normalize — cosine sim jadi dot product
        )
        return vectors

    def encode_single(self, text: str) -> list[float]:
        """Encode satu teks, return list[float] (untuk ChromaDB query)."""
        return self.encode([text], show_progress=False)[0].tolist()
