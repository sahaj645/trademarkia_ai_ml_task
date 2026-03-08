"""
FastAPI application entry-point.

Start with:
    uvicorn app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router, set_search_service

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle hook.

    On startup: load the SearchService (embedding model, FAISS index,
    clustering model). On shutdown: clean up resources.
    """
    logger.info("Starting up — loading SearchService …")
    try:
        from app.services.search_service import SearchService

        service = SearchService()
        set_search_service(service)
        logger.info("SearchService loaded successfully")
    except Exception:
        logger.exception("Failed to load SearchService — API will return 503")

    yield  # Application is running

    logger.info("Shutting down")


app = FastAPI(
    title="Semantic Search Service",
    description=(
        "Production-grade semantic search with FAISS vector retrieval, "
        "Fuzzy C-Means clustering, and a from-scratch semantic cache. "
        "Built on the 20 Newsgroups dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/health")
async def health():
    """Liveness probe."""
    return {"status": "ok"}
