"""
Search service — orchestrates the full query pipeline.

Flow:
    query → embed → detect cluster → cache lookup
        → HIT  : return cached result
        → MISS : FAISS search → store in cache → return result
"""

import logging
import os
from typing import Dict, Tuple

from app.cache.semantic_cache import SemanticCache
from app.clustering.fuzzy_clustering import FuzzyClustering
from app.embeddings.embedding_model import EmbeddingModel
from app.models.schemas import QueryResponse, SearchResultItem
from app.vectorstore.faiss_store import VectorStore

logger = logging.getLogger(__name__)

# Paths relative to project root
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")
INDEX_DIR = os.path.join(DATA_DIR, "index")
CLUSTER_DIR = os.path.join(DATA_DIR, "clustering")

TOP_K = 5


class SearchService:
    """Singleton-style service that holds all loaded components."""

    def __init__(self):
        logger.info("Initialising SearchService …")

        # 1. Embedding model
        self.embedding_model = EmbeddingModel()

        # 2. Vector store
        self.vector_store = VectorStore()
        self.vector_store.load_index(INDEX_DIR)

        # 3. Fuzzy clustering
        self.clustering = FuzzyClustering()
        self.clustering.load(CLUSTER_DIR)

        # 4. Semantic cache
        self.cache = SemanticCache()

        logger.info("SearchService ready (index=%d docs)", self.vector_store.index.ntotal)

    def query(self, query_text: str) -> QueryResponse:
        """Execute the full search pipeline for *query_text*."""

        # Step 1 — Embed the query
        query_embedding = self.embedding_model.encode(query_text)  # (1, D)
        query_vec = query_embedding[0]  # (D,)

        # Step 2 — Detect dominant cluster
        dominant_cluster, memberships = self.clustering.predict_cluster(query_vec)

        # Step 3 — Cache lookup
        cache_result = self.cache.lookup(query_vec, dominant_cluster)

        if cache_result is not None:
            entry, similarity = cache_result
            return QueryResponse(
                query=query_text,
                cache_hit=True,
                matched_query=entry.query,
                similarity_score=round(similarity, 4),
                results=entry.result,
                dominant_cluster=dominant_cluster,
                cluster_memberships=memberships,
            )

        # Step 4 — FAISS search (cache miss)
        raw_results = self.vector_store.search(query_vec, top_k=TOP_K)
        results = [
            SearchResultItem(doc_id=doc_id, score=round(score, 4), text=text[:500])
            for doc_id, score, text in raw_results
        ]

        # Step 5 — Store in cache
        self.cache.store(query_text, query_vec, results, dominant_cluster)

        return QueryResponse(
            query=query_text,
            cache_hit=False,
            matched_query=None,
            similarity_score=None,
            results=results,
            dominant_cluster=dominant_cluster,
            cluster_memberships=memberships,
        )
