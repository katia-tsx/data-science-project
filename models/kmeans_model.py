"""
K-Means clustering model implementation.
"""
from typing import Tuple, Optional
import numpy as np
from sklearn.cluster import KMeans
from config.settings import ClusteringConfig
from utils.logger import setup_logger

logger = setup_logger(__name__)


class KMeansModel:
    """
    K-Means clustering model wrapper.
    
    K-Means is an unsupervised learning algorithm that partitions data
    into K clusters by minimizing within-cluster sum of squares.
    """
    
    def __init__(self, config: Optional[ClusteringConfig] = None):
        """
        Initialize the K-Means model.
        
        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or ClusteringConfig()
        self.model = KMeans(
            n_clusters=self.config.kmeans_n_clusters,
            random_state=self.config.random_state,
            n_init=self.config.kmeans_n_init
        )
        self.labels: Optional[np.ndarray] = None
        self.centroids: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the K-Means model to the data.
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Cluster labels for each sample
        """
        logger.info(f"Training K-Means with {self.config.kmeans_n_clusters} clusters")
        
        self.model.fit(X)
        self.labels = self.model.labels_
        self.centroids = self.model.cluster_centers_
        
        logger.info(f"K-Means training completed. Found {len(self.centroids)} centroids")
        
        return self.labels
    
    def get_results(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get clustering results.
        
        Returns:
            Tuple containing:
                - labels: Cluster assignments
                - centroids: Cluster centers
                
        Raises:
            ValueError: If model has not been fitted yet.
        """
        if self.labels is None or self.centroids is None:
            raise ValueError("Model has not been fitted. Call fit() first.")
        return self.labels, self.centroids
    
    def get_inertia(self) -> float:
        """
        Get the inertia (within-cluster sum of squares) of the fitted model.
        
        Returns:
            Inertia value
            
        Raises:
            ValueError: If model has not been fitted yet.
        """
        if self.model.inertia_ is None:
            raise ValueError("Model has not been fitted. Call fit() first.")
        return self.model.inertia_

