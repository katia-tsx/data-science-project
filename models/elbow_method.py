"""
Elbow method implementation for optimal K selection.
"""
from typing import List, Optional, Tuple
import numpy as np
from sklearn.cluster import KMeans
from config.settings import ClusteringConfig
from utils.logger import setup_logger

logger = setup_logger(__name__)


class ElbowMethod:
    """
    Implements the elbow method for selecting optimal number of clusters.
    
    The elbow method plots the inertia (within-cluster sum of squares)
    for different values of K and looks for the "elbow" in the curve,
    which indicates the optimal number of clusters.
    """
    
    def __init__(self, config: Optional[ClusteringConfig] = None):
        """
        Initialize the elbow method calculator.
        
        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or ClusteringConfig()
        self.k_range = range(
            self.config.elbow_k_range[0],
            self.config.elbow_k_range[1]
        )
        self.inertias: List[float] = []
    
    def calculate(self, X: np.ndarray) -> Tuple[List[int], List[float]]:
        """
        Calculate inertias for different values of K.
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Tuple containing:
                - k_values: List of K values tested
                - inertias: List of inertia values for each K
        """
        logger.info(
            f"Calculating elbow method for K from {min(self.k_range)} to {max(self.k_range)}"
        )
        
        inertias = []
        for k in self.k_range:
            kmeans = KMeans(
                n_clusters=k,
                random_state=self.config.random_state,
                n_init=self.config.kmeans_n_init
            )
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
        
        self.inertias = inertias
        
        logger.info(f"Elbow method calculation completed for {len(inertias)} values of K")
        
        return list(self.k_range), self.inertias
    
    def get_results(self) -> Tuple[List[int], List[float]]:
        """
        Get calculated results.
        
        Returns:
            Tuple containing K values and their corresponding inertias
            
        Raises:
            ValueError: If calculation has not been performed yet.
        """
        if not self.inertias:
            raise ValueError("Calculation has not been performed. Call calculate() first.")
        return list(self.k_range), self.inertias

