"""
Semantic search over the paper corpus using Sentence-Transformers + FAISS.

Replaces the scattered "Sentence Transformers" / "Generate Full Embeddings"
/ "FAISS" cells in the notebook with a single reusable `PaperSearchEngine`
class that:

  1. Loads (or builds + caches) sentence embeddings for every paper.
  2. Loads (or builds + caches) a FAISS cosine-similarity index over them.
  3. Exposes `search(query, k)` returning ranked (score, paper_row) pairs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    rank: int
    score: float
    index: int
    title: str
    abstract: str


class PaperSearchEngine:
    """Encapsulates the embedding model, FAISS index, and paper corpus."""

    def __init__(self, df: pd.DataFrame):
        # Imported lazily so the module can be imported without these
        # (fairly heavy) optional dependencies installed yet.
        from sentence_transformers import SentenceTransformer
        import faiss

        self._faiss = faiss
        self.df = df.reset_index(drop=True)
        self.model = SentenceTransformer(settings.embedding_model_name)
        self.embeddings = self._load_or_build_embeddings()
        self.index = self._load_or_build_index()

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    def _load_or_build_embeddings(self) -> np.ndarray:
        path = settings.embeddings_path
        if path.exists():
            logger.info("Loading cached embeddings from %s", path)
            return np.load(path)

        logger.info("Encoding %d papers ...", len(self.df))
        embeddings = self.model.encode(
            self.df["paper_text"].tolist(),
            batch_size=settings.embedding_batch_size,
            show_progress_bar=True,
        )
        np.save(path, embeddings)
        logger.info("Saved embeddings to %s", path)
        return embeddings

    # ------------------------------------------------------------------
    # FAISS index
    # ------------------------------------------------------------------
    def _load_or_build_index(self):
        faiss = self._faiss
        path = settings.faiss_index_path

        if path.exists():
            logger.info("Loading cached FAISS index from %s", path)
            return faiss.read_index(str(path))

        logger.info("Building FAISS index ...")
        # normalize_L2 mutates in place, and cosine similarity on
        # normalized vectors == inner product, hence IndexFlatIP.
        faiss.normalize_L2(self.embeddings)
        index = faiss.IndexFlatIP(settings.embedding_dim)
        index.add(self.embeddings)
        faiss.write_index(index, str(path))
        logger.info("Saved FAISS index to %s (ntotal=%d)", path, index.ntotal)
        return index

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Return the top-k papers most similar to `query`."""
        query_embedding = self.model.encode([query])
        self._faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, k)

        results: list[SearchResult] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:  # FAISS pads with -1 if fewer than k results exist
                continue
            row = self.df.iloc[idx]
            results.append(
                SearchResult(
                    rank=rank,
                    score=round(float(score), 4),
                    index=int(idx),
                    title=row["title"],
                    abstract=row["abstract"],
                )
            )
        return results
