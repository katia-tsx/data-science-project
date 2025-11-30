"""
Hierarchical clustering model implementation.
"""
from typing import Tuple, Optional
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from config.settings import ClusteringConfig
from utils.logger import setup_logger

logger = setup_logger(__name__)


class HierarchicalModel:
    """
    Hierarchical clustering model wrapper.
    
    Hierarchical clustering builds a hierarchy of clusters either by
    merging smaller clusters (agglomerative) or splitting larger ones (divisive).
    """
    
    def __init__(self, config: Optional[ClusteringConfig] = None):
        """
        Initialize the hierarchical clustering model.
        
        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or ClusteringConfig()
        self.linkage_matrix: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit the hierarchical clustering model to the data.
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Tuple containing:
                - labels: Cluster assignments
                - linkage_matrix: Linkage matrix for dendrogram
        """
        logger.info(
            f"Training hierarchical clustering (method: {self.config.hierarchical_method})"
        )
        
        self.linkage_matrix = linkage(X, method=self.config.hierarchical_method)
        self.labels = fcluster(
            self.linkage_matrix,
            self.config.hierarchical_n_clusters,
            criterion='maxclust'
        )
        
        logger.info(
            f"Hierarchical clustering completed. Formed {len(set(self.labels))} clusters"
        )
        
        return self.labels, self.linkage_matrix
    
    def get_results(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get clustering results.
        
        Returns:
            Tuple containing labels and linkage matrix
            
        Raises:
            ValueError: If model has not been fitted yet.
        """
        if self.labels is None or self.linkage_matrix is None:
            raise ValueError("Model has not been fitted. Call fit() first.")
        return self.labels, self.linkage_matrix

