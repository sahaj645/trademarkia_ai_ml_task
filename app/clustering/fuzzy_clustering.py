"""
Fuzzy C-Means clustering for document embeddings.

Uses scikit-fuzzy's cmeans implementation. Dimensionality is reduced
via PCA before clustering to improve convergence speed and stability.
Optimal cluster count is determined using silhouette score.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)

# Search range for optimal cluster count
MIN_CLUSTERS = 5
MAX_CLUSTERS = 25
PCA_COMPONENTS = 50  # Reduce to 50 dims before clustering for speed


class FuzzyClustering:
    """Fuzzy C-Means clustering wrapper.

    Attributes:
        n_clusters: Chosen number of clusters.
        membership_matrix: (n_clusters, n_samples) fuzzy membership degrees.
        cluster_centers: (n_clusters, n_features) cluster centroids.
        pca: Fitted PCA transformer.
    """

    def __init__(self):
        self.n_clusters: int = 0
        self.membership_matrix: Optional[np.ndarray] = None
        self.cluster_centers: Optional[np.ndarray] = None
        self.pca: Optional[PCA] = None
        self._reduced_data: Optional[np.ndarray] = None

    def fit(
        self,
        embeddings: np.ndarray,
        min_clusters: int = MIN_CLUSTERS,
        max_clusters: int = MAX_CLUSTERS,
        pca_components: int = PCA_COMPONENTS,
        m: float = 2.0,
        error: float = 0.005,
        maxiter: int = 1000,
    ) -> "FuzzyClustering":
        """Fit Fuzzy C-Means on *embeddings*.

        Steps:
        1. PCA dimensionality reduction
        2. Grid search over cluster counts using silhouette score
        3. Final clustering with best k

        Args:
            embeddings: (N, D) array.
            min_clusters: Lower bound for k search.
            max_clusters: Upper bound for k search.
            pca_components: Number of PCA components.
            m: Fuzziness coefficient (>1; 2 is standard).
            error: Convergence threshold.
            maxiter: Maximum iterations.

        Returns:
            self
        """
        import skfuzzy as fuzz

        n_samples = embeddings.shape[0]
        pca_components = min(pca_components, n_samples, embeddings.shape[1])

        logger.info(
            "Reducing dimensionality: %d -> %d via PCA",
            embeddings.shape[1],
            pca_components,
        )
        self.pca = PCA(n_components=pca_components, random_state=42)
        reduced = self.pca.fit_transform(embeddings)
        self._reduced_data = reduced

        # Transpose: skfuzzy expects (n_features, n_samples)
        data_T = reduced.T

        # Clamp search range
        max_clusters = min(max_clusters, n_samples - 1)
        if max_clusters < min_clusters:
            max_clusters = min_clusters

        best_k = min_clusters
        best_score = -1.0
        scores: Dict[int, float] = {}

        logger.info(
            "Searching for optimal k in [%d, %d]", min_clusters, max_clusters
        )

        for k in range(min_clusters, max_clusters + 1):
            cntr, u, _, _, _, _, _ = fuzz.cmeans(
                data_T, c=k, m=m, error=error, maxiter=maxiter, seed=42
            )
            hard_labels = np.argmax(u, axis=0)

            # Silhouette score requires at least 2 distinct labels
            n_unique = len(set(hard_labels))
            if n_unique < 2:
                continue

            score = silhouette_score(reduced, hard_labels, sample_size=min(5000, n_samples))
            scores[k] = score
            logger.info("  k=%d  silhouette=%.4f", k, score)

            if score > best_score:
                best_score = score
                best_k = k

        logger.info("Optimal k=%d (silhouette=%.4f)", best_k, best_score)

        # Final fit with best k
        cntr, u, _, _, _, _, _ = fuzz.cmeans(
            data_T, c=best_k, m=m, error=error, maxiter=maxiter, seed=42
        )

        self.n_clusters = best_k
        self.cluster_centers = cntr
        self.membership_matrix = u  # shape: (n_clusters, n_samples)

        return self

    def get_document_memberships(self, doc_index: int) -> Dict[int, float]:
        """Return cluster membership probabilities for a single document.

        Example output: {0: 0.41, 3: 0.37, 6: 0.22}
        Only clusters with membership > 0.01 are included for readability.
        """
        if self.membership_matrix is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")

        memberships = self.membership_matrix[:, doc_index]
        return {
            int(c): round(float(memberships[c]), 4)
            for c in range(self.n_clusters)
            if memberships[c] > 0.01
        }

    def get_dominant_cluster(self, doc_index: int) -> int:
        """Return the cluster with highest membership for a document."""
        if self.membership_matrix is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        return int(np.argmax(self.membership_matrix[:, doc_index]))

    def predict_cluster(self, embedding: np.ndarray) -> Tuple[int, Dict[int, float]]:
        """Predict cluster memberships for a new embedding.

        Args:
            embedding: (D,) or (1, D) array.

        Returns:
            (dominant_cluster_id, {cluster_id: membership_prob})
        """
        import skfuzzy as fuzz

        if self.pca is None or self.cluster_centers is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")

        embedding = embedding.reshape(1, -1)
        reduced = self.pca.transform(embedding)
        data_T = reduced.T  # (n_features, 1)

        u, _, _, _, _, _ = fuzz.cmeans_predict(
            data_T, self.cluster_centers, m=2.0, error=0.005, maxiter=1000, seed=42
        )

        memberships = u[:, 0]
        dominant = int(np.argmax(memberships))
        member_dict = {
            int(c): round(float(memberships[c]), 4)
            for c in range(self.n_clusters)
            if memberships[c] > 0.01
        }

        return dominant, member_dict

    # ------------------------------------------------------------------ #
    #  Persistence                                                        #
    # ------------------------------------------------------------------ #

    def save(self, directory: str) -> None:
        """Persist clustering artefacts to disk."""
        Path(directory).mkdir(parents=True, exist_ok=True)

        np.save(os.path.join(directory, "membership_matrix.npy"), self.membership_matrix)
        np.save(os.path.join(directory, "cluster_centers.npy"), self.cluster_centers)

        # Save PCA model parameters
        if self.pca is not None:
            np.save(
                os.path.join(directory, "pca_components.npy"), self.pca.components_
            )
            np.save(os.path.join(directory, "pca_mean.npy"), self.pca.mean_)
            np.save(os.path.join(directory, "pca_explained_variance.npy"), self.pca.explained_variance_)
            meta = {
                "n_clusters": self.n_clusters,
                "pca_n_components": self.pca.n_components,
            }
        else:
            meta = {"n_clusters": self.n_clusters}

        with open(os.path.join(directory, "clustering_meta.json"), "w") as f:
            json.dump(meta, f)

        logger.info("Saved clustering (k=%d) to %s", self.n_clusters, directory)

    def load(self, directory: str) -> "FuzzyClustering":
        """Load clustering artefacts from disk."""
        self.membership_matrix = np.load(
            os.path.join(directory, "membership_matrix.npy")
        )
        self.cluster_centers = np.load(
            os.path.join(directory, "cluster_centers.npy")
        )

        with open(os.path.join(directory, "clustering_meta.json"), "r") as f:
            meta = json.load(f)
        self.n_clusters = meta["n_clusters"]

        # Restore PCA
        pca_components_path = os.path.join(directory, "pca_components.npy")
        if os.path.exists(pca_components_path):
            components = np.load(pca_components_path)
            mean = np.load(os.path.join(directory, "pca_mean.npy"))
            n_components = meta.get("pca_n_components", components.shape[0])
            self.pca = PCA(n_components=n_components)
            self.pca.components_ = components
            self.pca.mean_ = mean
            # Set required attributes for transform()
            self.pca.n_features_in_ = mean.shape[0]
            
            explained_variance_path = os.path.join(directory, "pca_explained_variance.npy")
            if os.path.exists(explained_variance_path):
                self.pca.explained_variance_ = np.load(explained_variance_path)

        logger.info(
            "Loaded clustering (k=%d) from %s", self.n_clusters, directory
        )
        return self
