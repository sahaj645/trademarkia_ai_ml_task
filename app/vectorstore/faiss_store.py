"""
FAISS-backed vector store for semantic search.

Uses IndexFlatIP (inner-product) on L2-normalized vectors, which is
mathematically equivalent to cosine similarity but leverages FAISS's
optimized BLAS routines for fast retrieval.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5


class VectorStore:
    """In-memory FAISS index with document metadata storage.

    Attributes:
        dimension: Embedding dimensionality (384 for MiniLM-L6-v2).
        index: FAISS IndexFlatIP instance.
        documents: Mapping from integer ID to raw document text.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self.documents: Dict[int, str] = {}
        self._next_id: int = 0

    # ------------------------------------------------------------------ #
    #  Core operations                                                    #
    # ------------------------------------------------------------------ #

    def add_documents(
        self,
        embeddings: np.ndarray,
        texts: List[str],
        ids: Optional[List[int]] = None,
    ) -> None:
        """Add documents and their embeddings to the index.

        Args:
            embeddings: (N, D) float32 array, should be L2-normalized.
            texts: Corresponding raw text for each embedding.
            ids: Optional explicit integer IDs; auto-assigned if omitted.
        """
        if len(embeddings) != len(texts):
            raise ValueError(
                f"Embedding count ({len(embeddings)}) != text count ({len(texts)})"
            )

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        if ids is None:
            ids = list(range(self._next_id, self._next_id + len(texts)))
            self._next_id += len(texts)

        # Store document text by ID
        for doc_id, text in zip(ids, texts):
            self.documents[doc_id] = text

        self.index.add(embeddings)
        logger.info(
            "Added %d documents (total index size: %d)", len(texts), self.index.ntotal
        )

    def search(
        self, query_embedding: np.ndarray, top_k: int = DEFAULT_TOP_K
    ) -> List[Tuple[int, float, str]]:
        """Search for the top-k most similar documents.

        Args:
            query_embedding: (1, D) or (D,) float32 array, L2-normalized.
            top_k: Number of results to return.

        Returns:
            List of (doc_id, similarity_score, raw_text) tuples,
            sorted by descending similarity.
        """
        if self.index.ntotal == 0:
            logger.warning("Search called on empty index")
            return []

        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1), dtype=np.float32
        )

        # Clamp top_k to index size
        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query, k)

        results = []
        for score, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            doc_text = self.documents.get(int(idx), "")
            results.append((int(idx), float(score), doc_text))

        return results

    # ------------------------------------------------------------------ #
    #  Persistence                                                        #
    # ------------------------------------------------------------------ #

    def save_index(self, directory: str) -> None:
        """Save FAISS index and document metadata to *directory*."""
        Path(directory).mkdir(parents=True, exist_ok=True)

        index_path = os.path.join(directory, "faiss.index")
        docs_path = os.path.join(directory, "documents.json")

        faiss.write_index(self.index, index_path)

        # JSON keys must be strings
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(
                {str(k): v for k, v in self.documents.items()},
                f,
                ensure_ascii=False,
            )

        logger.info("Saved index (%d vectors) to %s", self.index.ntotal, directory)

    def load_index(self, directory: str) -> None:
        """Load a previously saved FAISS index and document metadata."""
        index_path = os.path.join(directory, "faiss.index")
        docs_path = os.path.join(directory, "documents.json")

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")

        self.index = faiss.read_index(index_path)
        self.dimension = self.index.d

        with open(docs_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
            self.documents = {int(k): v for k, v in raw.items()}

        self._next_id = max(self.documents.keys(), default=-1) + 1
        logger.info(
            "Loaded index (%d vectors, %d docs) from %s",
            self.index.ntotal,
            len(self.documents),
            directory,
        )
