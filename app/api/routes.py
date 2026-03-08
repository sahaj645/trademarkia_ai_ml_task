"""
FastAPI route definitions.

Endpoints:
    POST   /query        — semantic search with cache
    GET    /cache/stats  — cache metrics
    DELETE /cache        — flush cache
"""

from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    CacheFlushResponse,
    CacheStatsResponse,
    QueryRequest,
    QueryResponse,
)

router = APIRouter()

# The search service instance is injected at app startup (see main.py)
_search_service = None


def set_search_service(service):
    """Called from main.py to inject the initialised SearchService."""
    global _search_service
    _search_service = service


def _get_service():
    if _search_service is None:
        raise HTTPException(
            status_code=503,
            detail="Search service is not initialised. Run ingest_dataset.py first.",
        )
    return _search_service


# ------------------------------------------------------------------ #
#  POST /query                                                        #
# ------------------------------------------------------------------ #


@router.post("/query", response_model=QueryResponse)
async def search_query(request: QueryRequest):
    """Perform semantic search with cache-accelerated lookup."""
    service = _get_service()
    try:
        return service.query(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------ #
#  GET /cache/stats                                                   #
# ------------------------------------------------------------------ #


@router.get("/cache/stats", response_model=CacheStatsResponse)
async def cache_stats():
    """Return cache hit/miss statistics."""
    service = _get_service()
    return CacheStatsResponse(**service.cache.get_stats())


# ------------------------------------------------------------------ #
#  DELETE /cache                                                      #
# ------------------------------------------------------------------ #


@router.delete("/cache", response_model=CacheFlushResponse)
async def flush_cache():
    """Clear all cache entries and reset metrics."""
    service = _get_service()
    stats = service.cache.flush()
    return CacheFlushResponse(
        message="Cache flushed successfully",
        flushed_entries=stats["total_entries"],
    )
