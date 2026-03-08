"""
Pydantic models for API request / response validation.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Input schema for the /query endpoint."""

    query: str = Field(..., min_length=1, description="Search query text")


class SearchResultItem(BaseModel):
    """A single search result document."""

    doc_id: int
    score: float
    text: str


class QueryResponse(BaseModel):
    """Output schema for the /query endpoint."""

    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    results: List[SearchResultItem]
    dominant_cluster: int
    cluster_memberships: Optional[Dict[int, float]] = None


class CacheStatsResponse(BaseModel):
    """Output schema for GET /cache/stats."""

    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float
    threshold: float
    clusters_in_cache: int


class CacheFlushResponse(BaseModel):
    """Output schema for DELETE /cache."""

    message: str
    flushed_entries: int
