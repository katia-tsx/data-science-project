"""
Data generation module for creating synthetic datasets.
"""
from typing import Tuple, Optional
import numpy as np
from sklearn.datasets import make_blobs
from config.settings import ClusteringConfig
from utils.logger import setup_logger

logger = setup_logger(__name__)


class DataGenerator:
    """
    Generates synthetic datasets for clustering demonstrations.
    
    This class is responsible for creating datasets with known cluster
    structures that can be used to test and visualize clustering algorithms.
    """
    
    def __init__(self, config: Optional[ClusteringConfig] = None):
        """
        Initialize the data generator.
        
        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or ClusteringConfig()
        self.X: Optional[np.ndarray] = None
        self.y_true: Optional[np.ndarray] = None
    
    def generate_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic dataset using make_blobs.
        
        Returns:
            Tuple containing:
                - X: Feature matrix of shape (n_samples, n_features)
                - y_true: True cluster labels of shape (n_samples,)
        """
        logger.info(f"Generating synthetic dataset with {self.config.n_clusters} clusters")
        
        self.X, self.y_true = make_blobs(
            n_samples=self.config.n_samples,
            centers=self.config.n_clusters,
            n_features=self.config.n_features,
            cluster_std=self.config.cluster_std,
            random_state=self.config.random_state
        )
        
        logger.info(f"Dataset generated: {self.X.shape[0]} samples, {self.X.shape[1]} features")
        
        return self.X, self.y_true
    
    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the generated dataset.
        
        Returns:
            Tuple containing feature matrix and true labels.
            
        Raises:
            ValueError: If data has not been generated yet.
        """
        if self.X is None or self.y_true is None:
            raise ValueError("Data has not been generated. Call generate_data() first.")
        return self.X, self.y_true

