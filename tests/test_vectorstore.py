import pytest
import numpy as np
from app.vectorstore.faiss_store import VectorStore
import os

def test_vectorstore_init():
    vs = VectorStore(dimension=128)
    assert vs.dimension == 128
    assert vs.index.ntotal == 0

def test_vectorstore_add_and_search():
    vs = VectorStore(dimension=3)
    
    # Normalized vectors
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    
    texts = ["doc a", "doc b", "doc c"]
    
    vs.add_documents(embeddings, texts)
    assert vs.index.ntotal == 3
    
    # Search for [1,0,0]
    results = vs.search(embeddings[0], top_k=2)
    
    assert len(results) == 2
    # First hit should be doc 0
    assert results[0][0] == 0
    assert results[0][1] > 0.99
    assert results[0][2] == "doc a"

def test_vectorstore_persistence(tmp_path):
    d = str(tmp_path)
    
    vs1 = VectorStore(dimension=2)
    embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
    vs1.add_documents(embeddings, ["hello"])
    
    vs1.save_index(d)
    
    vs2 = VectorStore()
    vs2.load_index(d)
    
    assert vs2.dimension == 2
    assert vs2.index.ntotal == 1
    assert vs2.documents[0] == "hello"
