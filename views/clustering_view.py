"""
Clustering visualization implementations.
"""
from typing import Tuple, List
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
from config.settings import ClusteringConfig
from views.base_view import BaseView
from utils.logger import setup_logger

logger = setup_logger(__name__)


class ClusteringView(BaseView):
    """
    Visualization class for clustering algorithm results.
    
    Provides methods to generate various plots including original data,
    clustering results, dendrograms, and elbow method plots.
    """
    
    def __init__(self, config: ClusteringConfig):
        """
        Initialize the clustering view.
        
        Args:
            config: Configuration object for visualization parameters
        """
        super().__init__(config)
    
    def plot_original_data(self, X: np.ndarray, y_true: np.ndarray, 
                          title: str = "Dataset Original") -> None:
        """
        Plot the original dataset with true cluster labels.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y_true: True cluster labels
            title: Plot title
        """
        self.create_figure()
        self.increment_figure_counter()
        
        scatter = plt.scatter(
            X[:, 0], X[:, 1],
            c=y_true,
            cmap=self.config.cmap,
            s=50,
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Caracteristica 1 (Feature 1)', fontsize=12)
        plt.ylabel('Caracteristica 2 (Feature 2)', fontsize=12)
        plt.colorbar(scatter, label='Cluster Real')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        logger.debug(f"Generated plot: {title}")
    
    def plot_kmeans_result(self, X: np.ndarray, labels: np.ndarray,
                          centroids: np.ndarray,
                          title: str = "Resultado de K-Means") -> None:
        """
        Plot K-Means clustering results with centroids.
        
        Args:
            X: Feature matrix
            labels: Cluster assignments from K-Means
            centroids: Cluster center coordinates
            title: Plot title
        """
        self.create_figure()
        self.increment_figure_counter()
        
        scatter = plt.scatter(
            X[:, 0], X[:, 1],
            c=labels,
            cmap='Set2',
            s=50,
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        
        plt.scatter(
            centroids[:, 0],
            centroids[:, 1],
            c='red',
            marker='x',
            s=200,
            linewidths=3,
            label='Centroides',
            zorder=10
        )
        
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Caracteristica 1 (Feature 1)', fontsize=12)
        plt.ylabel('Caracteristica 2 (Feature 2)', fontsize=12)
        plt.colorbar(scatter, label='Cluster K-Means')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        logger.debug(f"Generated plot: {title}")
    
    def plot_dbscan_result(self, X: np.ndarray, labels: np.ndarray,
                          title: str = "Resultado de DBSCAN") -> None:
        """
        Plot DBSCAN clustering results with noise points highlighted.
        
        Args:
            X: Feature matrix
            labels: Cluster assignments from DBSCAN (-1 indicates noise)
            title: Plot title
        """
        self.create_figure()
        self.increment_figure_counter()
        
        unique_labels = set(labels)
        n_clusters = len(unique_labels) - (1 if -1 in labels else 0)
        
        colors_map = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(unique_labels, colors_map):
            if k == -1:
                class_member_mask = (labels == k)
                xy = X[class_member_mask]
                plt.scatter(
                    xy[:, 0], xy[:, 1],
                    c='black',
                    s=50,
                    alpha=0.5,
                    marker='x',
                    label='Ruido (Outliers)'
                )
            else:
                class_member_mask = (labels == k)
                xy = X[class_member_mask]
                plt.scatter(
                    xy[:, 0], xy[:, 1],
                    c=[col],
                    s=50,
                    alpha=0.7,
                    edgecolors='black',
                    linewidth=0.5,
                    label=f'Cluster {k}'
                )
        
        plt.title(
            f"{title} (Clusters encontrados: {n_clusters})",
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        plt.xlabel('Caracteristica 1 (Feature 1)', fontsize=12)
        plt.ylabel('Caracteristica 2 (Feature 2)', fontsize=12)
        plt.legend(fontsize=9, loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        logger.debug(f"Generated plot: {title}")
    
    def plot_dendrogram(self, linkage_matrix: np.ndarray,
                       title: str = "Dendrograma - Clustering Jerarquico") -> None:
        """
        Plot hierarchical clustering dendrogram.
        
        Args:
            linkage_matrix: Linkage matrix from hierarchical clustering
            title: Plot title
        """
        self.create_figure(figsize=(12, 8))
        self.increment_figure_counter()
        
        dendrogram(
            linkage_matrix,
            truncate_mode='level',
            p=5,
            show_leaf_counts=True,
            leaf_rotation=90,
            leaf_font_size=10
        )
        
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Indice del Punto o Cluster', fontsize=12)
        plt.ylabel('Distancia', fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        logger.debug(f"Generated plot: {title}")
    
    def plot_elbow_method(self, k_range: List[int], inertias: List[float],
                         title: str = "Metodo del Codo para Elegir K",
                         optimal_k: int = None) -> None:
        """
        Plot elbow method curve for optimal K selection.
        
        Args:
            k_range: List of K values tested
            inertias: List of inertia values for each K
            title: Plot title
            optimal_k: Optional K value to highlight as optimal
        """
        self.create_figure()
        self.increment_figure_counter()
        
        plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('Numero de Clusters (K)', fontsize=12)
        plt.ylabel('Inercia (Suma de distancias al cuadrado)', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
        plt.grid(True, alpha=0.3)
        plt.xticks(k_range)
        
        if optimal_k and optimal_k in k_range:
            idx = k_range.index(optimal_k)
            plt.plot(
                optimal_k,
                inertias[idx],
                'ro',
                markersize=12,
                label=f'K optimo sugerido: {optimal_k}'
            )
            plt.legend(fontsize=10)
        
        plt.tight_layout()
        
        logger.debug(f"Generated plot: {title}")

