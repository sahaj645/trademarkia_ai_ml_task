# Semantic Search Service

Production-grade semantic search implementation built from scratch, leveraging the **20 Newsgroups Dataset**. 

This repository implements a full NLP inference pipeline involving deterministic text preprocessing, dense vector embeddings, a FAISS vector database, Fuzzy C-Means clustering, and a mathematically-optimized custom semantic cache layer exposed via FastAPI.

## Architectural Overview

1.  **Ingestion**: Deterministically strips Usenet-specific noise (headers, quoted replies, signatures) and collapses whitespace/punctuation.
2.  **Embeddings**: Text is encoded using `sentence-transformers/all-MiniLM-L6-v2` (justified for high STS performance vs footprint/latency tradeoffs).
3.  **Indexing**: Normalized vectors stored in a `faiss.IndexFlatIP` (inner product) for exact nearest neighbor cosine similarity search.
4.  **Clustering**: Fuzzy C-Means (with automatic Silhouette score `$k$`-selection) creates non-exclusive categorical memberships.
5.  **Caching**: A custom cache dict partitioned by `.dominant_cluster`. 
6.  **Serving**: FastAPI layer.

### Cache Algorithm & Complexity
The `SemanticCache` class is manually implemented in pure Python.
Instead of looping over *all* cached embeddings to find a match (Time: $O(N)$ dot products), or building complex graphs, this cache leverages the fuzzy clustering matrix.

*Algorithm*: 
Cache entries are bucketed by their **dominant cluster**. When a new query arrives, its dominant cluster is predicted (Time: $O(1)$ w.r.t cache size). The search only calculates cosine similarity against entries *in that specific cluster*.
*Improvement*: Complexity drops to $O(N/C)$ where $C$ is the number of distinct clusters (e.g., 10-20), yielding an instant 10-20x caching speedup.

## Usage Guide

### Prerequisites
Requires Python 3.11+ and optionally Docker.

### Local Installation & Ingestion
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the ingestion pipeline (Downloads data, embedding, clustering)
# THIS IS REQUIRED BEFORE RUNNING THE API.
python scripts/ingest_dataset.py

# 3. Start the API
uvicorn app.main:app --reload
```

### API Usage

Search for documents (First time will be a Cache MISS):
```bash
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"query": "space exploration missions"}'
```

Search again with a slightly different query (Should Trigger a Cache HIT if similarity > 0.85):
```bash
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"query": "missions exploring space"}'
```

View Cache Statistics:
```bash
curl http://localhost:8000/cache/stats
```

### Running Tests and Benchmarks
```bash
# Run complete test suite
python -m pytest tests/ -v

# Run the cache latency comparison benchmark
python benchmarks/cache_latency.py
```

### Docker
```bash
docker-compose up --build
```
*(Note: the Dockerfile automatically runs the data ingestion script during image build)*
