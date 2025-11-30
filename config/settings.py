"""
Configuration settings for the clustering demonstration.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class ClusteringConfig:
    """Configuration parameters for clustering algorithms and visualization."""
    
    # Dataset generation parameters
    n_samples: int = 300
    n_features: int = 2
    n_clusters: int = 3
    cluster_std: float = 0.60
    random_state: int = 42
    
    # K-Means parameters
    kmeans_n_clusters: int = 3
    kmeans_n_init: int = 10
    
    # DBSCAN parameters
    dbscan_eps: float = 0.5
    dbscan_min_samples: int = 5
    
    # Hierarchical clustering parameters
    hierarchical_n_clusters: int = 3
    hierarchical_method: str = 'ward'
    
    # Elbow method parameters
    elbow_k_range: Tuple[int, int] = (1, 11)
    
    # Visualization parameters
    figure_size: Tuple[int, int] = (12, 8)
    font_size: int = 10
    dpi: int = 100
    
    # Color scheme
    color_palette: str = 'husl'
    cmap: str = 'viridis'

