"""
Embedding pipeline using sentence-transformers/all-MiniLM-L6-v2.

Model choice justification:
─────────────────────────────
• **Good semantic performance**: Trained on 1B+ sentence pairs; achieves
  strong scores on STS benchmarks, capturing paraphrase and topical
  similarity well — ideal for newsgroup-style text.
• **Low latency**: 6-layer MiniLM produces 384-dim embeddings in ~5 ms
  per sentence on CPU, enabling real-time search and cache lookups.
• **Small footprint**: ~80 MB model size fits comfortably in memory and
  inside Docker containers without GPU requirements.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# Default model identifier — can be overridden via environment variable
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = 384  # Output dimensionality of all-MiniLM-L6-v2
BATCH_SIZE = 128  # Batch size for encoding (tuned for CPU throughput)


class EmbeddingModel:
    """Wrapper around SentenceTransformer for batch and single-query encoding."""

    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.dimension = EMBEDDING_DIM
        logger.info("Embedding model loaded (dim=%d)", self.dimension)

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = BATCH_SIZE,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode one or more texts into dense vectors.

        Args:
            texts: Single string or list of strings.
            batch_size: Number of texts per forward pass.
            show_progress: Whether to display a progress bar.
            normalize: L2-normalize vectors for cosine similarity via dot product.

        Returns:
            np.ndarray of shape (n_texts, dimension).
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
        )
        return np.array(embeddings, dtype=np.float32)

    @staticmethod
    def save_embeddings(embeddings: np.ndarray, path: str) -> None:
        """Persist embeddings to disk as a .npy file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
        logger.info("Saved %d embeddings to %s", len(embeddings), path)

    @staticmethod
    def load_embeddings(path: str) -> Optional[np.ndarray]:
        """Load embeddings from a .npy file."""
        if os.path.exists(path):
            embeddings = np.load(path)
            logger.info("Loaded %d embeddings from %s", len(embeddings), path)
            return embeddings
        logger.warning("Embeddings file not found: %s", path)
        return None
