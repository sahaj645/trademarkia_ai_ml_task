"""
Ingest, process, embed, and index the 20 Newsgroups dataset.

This script:
1. Downloads the 20 Newsgroups dataset via sklearn.
2. Applies the deterministic cleaning pipeline.
3. Computes dense embeddings using all-MiniLM-L6-v2.
4. Adds the embeddings and raw text to a FAISS index.
5. Performs Fuzzy C-Means clustering to determine optimal semantic groups.
6. Persists all models and data to disk.
"""

import logging
import os
import sys
from typing import List

from sklearn.datasets import fetch_20newsgroups

# Ensure python path includes project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.clustering.fuzzy_clustering import FuzzyClustering
from app.embeddings.embedding_model import EmbeddingModel
from app.utils.preprocessing import clean_corpus
from app.vectorstore.faiss_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
INDEX_DIR = os.path.join(DATA_DIR, "index")
CLUSTER_DIR = os.path.join(DATA_DIR, "clustering")


def main():
    logger.info("==================================================")
    logger.info("  Starting Data Ingestion Pipeline")
    logger.info("==================================================")

    # 1. Download dataset (limit size for demonstration)
    logger.info("Downloading dataset (train split) ...")
    newsgroups = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    raw_docs: List[str] = newsgroups.data
    logger.info("Downloaded %d documents", len(raw_docs))

    # Keep only reasonably sized texts to filter out empty/tiny noise
    # and limit total docs for reasonable processing time in tests ~ 3000
    filtered_docs = [doc for doc in raw_docs if len(doc) > 50][:3000]
    logger.info("Filtered down to %d documents for processing", len(filtered_docs))

    # 2. Clean dataset
    logger.info("Cleaning documents ...")
    cleaned_docs = clean_corpus(filtered_docs)

    # 3. Generate embeddings
    logger.info("Generating embeddings (this may take a minute) ...")
    embedding_model = EmbeddingModel()
    embeddings = embedding_model.encode(cleaned_docs, show_progress=True)
    logger.info("Generated %d embeddings of shape %s", len(embeddings), embeddings.shape)

    # 4. Build FAISS index
    logger.info("Building FAISS index ...")
    vector_store = VectorStore(dimension=embedding_model.dimension)
    vector_store.add_documents(embeddings, cleaned_docs)

    # 5. Fuzzy Clustering
    logger.info("Running Fuzzy C-Means clustering with optimal k search ...")
    clustering = FuzzyClustering()
    # Using small max_clusters for faster processing during run
    clustering.fit(embeddings, min_clusters=5, max_clusters=15, pca_components=50)

    # 6. Save artefacts
    logger.info("Saving models and data to %s ...", DATA_DIR)
    os.makedirs(DATA_DIR, exist_ok=True)

    vector_store.save_index(INDEX_DIR)
    clustering.save(CLUSTER_DIR)

    # Generate a demo document membership file
    logger.info("Generating sample memberships ...")
    with open(os.path.join(DATA_DIR, "sample_memberships.txt"), "w") as f:
        for i in range(min(10, len(embeddings))):
            memberships = clustering.get_document_memberships(i)
            dominant = clustering.get_dominant_cluster(i)
            f.write(f"Doc {i}: Dominant={dominant}, Memberships={memberships}\n")

    logger.info("==================================================")
    logger.info("  Ingestion Complete! System is ready to run.")
    logger.info("==================================================")


if __name__ == "__main__":
    main()
