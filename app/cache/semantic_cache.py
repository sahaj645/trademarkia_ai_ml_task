"""
Hand-built semantic cache with cluster-indexed lookup.

No external caching libraries (Redis, etc.) are used. The cache stores
entries in a dictionary indexed by cluster ID, enabling O(k/C) lookups
instead of O(k) by restricting similarity search to the query's
dominant cluster.

Complexity improvement:
─────────────────────
  Naïve cache:   O(N) cosine comparisons per lookup where N = total entries.
  This cache:    O(N/C) where C = number of clusters. With C=20 clusters,
                 this is a ~20× reduction in comparisons per lookup.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.85


@dataclass
class CacheEntry:
    """A single cached query result."""

    query: str
    embedding: np.ndarray
    result: Any
    cluster: int
    timestamp: float = field(default_factory=time.time)


class SemanticCache:
    """Cluster-indexed semantic cache for search results.

    Cache structure:
        _store: Dict[cluster_id, List[CacheEntry]]

    Lookup algorithm:
        1. Embed the query (done externally, passed in).
        2. Detect dominant cluster (done externally, passed in).
        3. Retrieve all cache entries in that cluster.
        4. Compute cosine similarity between query embedding and each entry.
        5. If max similarity > threshold → cache hit.

    Metrics tracked:
        total_entries, hit_count, miss_count, hit_rate
    """

    def __init__(self, threshold: float = SIMILARITY_THRESHOLD):
        self.threshold = threshold
        self._store: Dict[int, List[CacheEntry]] = {}
        self.hit_count: int = 0
        self.miss_count: int = 0

    # ------------------------------------------------------------------ #
    #  Lookup                                                             #
    # ------------------------------------------------------------------ #

    def lookup(
        self,
        query_embedding: np.ndarray,
        dominant_cluster: int,
    ) -> Optional[Tuple[CacheEntry, float]]:
        """Search the cache for a semantically similar query.

        Args:
            query_embedding: L2-normalized (D,) vector.
            dominant_cluster: Cluster ID to restrict search.

        Returns:
            (CacheEntry, similarity) if hit, else None.
        """
        entries = self._store.get(dominant_cluster, [])
        if not entries:
            self.miss_count += 1
            return None

        best_entry: Optional[CacheEntry] = None
        best_sim: float = -1.0

        query_vec = query_embedding.flatten()

        for entry in entries:
            # Cosine similarity (vectors are L2-normalized, so dot product suffices)
            sim = float(np.dot(query_vec, entry.embedding.flatten()))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_sim >= self.threshold and best_entry is not None:
            self.hit_count += 1
            logger.debug(
                "Cache HIT (sim=%.4f, cluster=%d)", best_sim, dominant_cluster
            )
            return best_entry, best_sim

        self.miss_count += 1
        logger.debug(
            "Cache MISS (best_sim=%.4f < threshold=%.2f, cluster=%d)",
            best_sim,
            self.threshold,
            dominant_cluster,
        )
        return None

    # ------------------------------------------------------------------ #
    #  Store                                                              #
    # ------------------------------------------------------------------ #

    def store(
        self,
        query: str,
        query_embedding: np.ndarray,
        result: Any,
        dominant_cluster: int,
    ) -> None:
        """Add an entry to the cache under the specified cluster."""
        entry = CacheEntry(
            query=query,
            embedding=query_embedding.flatten(),
            result=result,
            cluster=dominant_cluster,
        )

        if dominant_cluster not in self._store:
            self._store[dominant_cluster] = []

        self._store[dominant_cluster].append(entry)
        logger.debug(
            "Cached query in cluster %d (total entries: %d)",
            dominant_cluster,
            self.total_entries,
        )

    # ------------------------------------------------------------------ #
    #  Metrics                                                            #
    # ------------------------------------------------------------------ #

    @property
    def total_entries(self) -> int:
        return sum(len(entries) for entries in self._store.values())

    @property
    def hit_rate(self) -> float:
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total > 0 else 0.0

    def get_stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        return {
            "total_entries": self.total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": round(self.hit_rate, 4),
            "threshold": self.threshold,
            "clusters_in_cache": len(self._store),
        }

    # ------------------------------------------------------------------ #
    #  Flush                                                              #
    # ------------------------------------------------------------------ #

    def flush(self) -> Dict[str, Any]:
        """Clear all cache entries and reset metrics.

        Returns:
            Stats snapshot taken *before* flushing.
        """
        stats = self.get_stats()
        self._store.clear()
        self.hit_count = 0
        self.miss_count = 0
        logger.info("Cache flushed (%d entries removed)", stats["total_entries"])
        return stats
