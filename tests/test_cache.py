import pytest
import numpy as np
from app.cache.semantic_cache import SemanticCache, CacheEntry

def test_cache_miss_empty():
    """Cache should miss when empty."""
    cache = SemanticCache()
    query_vec = np.random.rand(1, 384).astype(np.float32)
    # L2 normalize
    query_vec = query_vec / np.linalg.norm(query_vec)
    
    result = cache.lookup(query_vec, dominant_cluster=0)
    assert result is None
    assert cache.miss_count == 1
    assert cache.hit_count == 0

def test_cache_hit():
    """Cache should hit on same/similar query in same cluster."""
    cache = SemanticCache(threshold=0.85)
    
    query_text = "test query"
    v = np.random.rand(1, 384).astype(np.float32)
    v = v / np.linalg.norm(v)
    
    # Store
    cache.store(query_text, v, [{"doc_id": 1}], dominant_cluster=0)
    assert cache.total_entries == 1
    
    # Exact vector lookup
    result = cache.lookup(v, dominant_cluster=0)
    
    assert result is not None
    entry, sim = result
    assert sim > 0.99
    assert entry.query == query_text
    assert cache.hit_count == 1

def test_cache_miss_cross_cluster():
    """Cache shouldn't search across clusters, even with identical vectors."""
    cache = SemanticCache()
    
    v = np.random.rand(1, 384).astype(np.float32)
    v = v / np.linalg.norm(v)
    
    cache.store("q1", v, [], dominant_cluster=1)
    
    # Look up in different cluster
    result = cache.lookup(v, dominant_cluster=2)
    assert result is None
    
def test_cache_flush():
    cache = SemanticCache()
    v = np.ones((1, 384), dtype=np.float32)
    v = v / np.linalg.norm(v)
    
    cache.store("q1", v, [], dominant_cluster=0)
    cache.lookup(v, dominant_cluster=0) # trigger a hit
    
    assert cache.hit_count == 1
    assert cache.total_entries == 1
    
    cache.flush()
    
    assert cache.hit_count == 0
    assert cache.total_entries == 0
