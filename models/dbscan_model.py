"""
DBSCAN clustering model implementation.
"""
from typing import Optional
import numpy as np
from sklearn.cluster import DBSCAN
from config.settings import ClusteringConfig
from utils.logger import setup_logger

logger = setup_logger(__name__)


class DBSCANModel:
    """
    DBSCAN clustering model wrapper.
    
    DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
    groups together points that are closely packed together and marks
    points in low-density regions as outliers.
    """
    
    def __init__(self, config: Optional[ClusteringConfig] = None):
        """
        Initialize the DBSCAN model.
        
        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or ClusteringConfig()
        self.model = DBSCAN(
            eps=self.config.dbscan_eps,
            min_samples=self.config.dbscan_min_samples
        )
        self.labels: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the DBSCAN model to the data.
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Cluster labels for each sample (-1 indicates noise/outlier)
        """
        logger.info(
            f"Training DBSCAN (eps={self.config.dbscan_eps}, "
            f"min_samples={self.config.dbscan_min_samples})"
        )
        
        self.model.fit(X)
        self.labels = self.model.labels_
        
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = list(self.labels).count(-1)
        
        logger.info(
            f"DBSCAN training completed. Found {n_clusters} clusters, "
            f"{n_noise} noise points"
        )
        
        return self.labels
    
    def get_results(self) -> np.ndarray:
        """
        Get clustering results.
        
        Returns:
            Cluster labels for each sample
            
        Raises:
            ValueError: If model has not been fitted yet.
        """
        if self.labels is None:
            raise ValueError("Model has not been fitted. Call fit() first.")
        return self.labels

