"""
Main controller for orchestrating the clustering demonstration.
"""
from typing import Optional
import numpy as np
from config.settings import ClusteringConfig
from models import (
    DataGenerator,
    KMeansModel,
    DBSCANModel,
    HierarchicalModel,
    ElbowMethod
)
from views.clustering_view import ClusteringView
from utils.logger import setup_logger

logger = setup_logger(__name__)


class ClusteringController:
    """
    Main controller that orchestrates the clustering demonstration workflow.
    
    This class coordinates between models (data generation and clustering algorithms)
    and views (visualization) to execute a complete demonstration.
    """
    
    def __init__(self, config: Optional[ClusteringConfig] = None):
        """
        Initialize the clustering controller.
        
        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or ClusteringConfig()
        self.data_generator = DataGenerator(self.config)
        self.view = ClusteringView(self.config)
        self.X: Optional[np.ndarray] = None
        self.y_true: Optional[np.ndarray] = None
        
        # Store trained models for reuse
        self.kmeans_model: Optional[KMeansModel] = None
        self.dbscan_model: Optional[DBSCANModel] = None
        self.hierarchical_model: Optional[HierarchicalModel] = None
    
    def run_full_demo(self) -> None:
        """
        Execute the complete clustering demonstration.
        
        This method performs the full workflow:
        1. Generate synthetic dataset
        2. Visualize original data
        3. Apply elbow method
        4. Apply K-Means (main algorithm)
        5. Apply DBSCAN (optional)
        6. Apply hierarchical clustering (optional)
        7. Print conclusions
        8. Display all visualizations
        """
        logger.info("Starting clustering demonstration")
        
        self._generate_dataset()
        self._visualize_original_data()
        self._apply_elbow_method()
        self._apply_kmeans()
        self._apply_dbscan()
        self._apply_hierarchical_clustering()
        self._print_conclusions()
        self._display_all_plots()
        
        logger.info("Clustering demonstration completed successfully")
    
    def _generate_dataset(self) -> None:
        """Generate the synthetic dataset."""
        logger.info("Step 1: Generating synthetic dataset")
        self.X, self.y_true = self.data_generator.generate_data()
    
    def _visualize_original_data(self) -> None:
        """Visualize the original dataset with true labels."""
        logger.info("Step 2: Visualizing original dataset")
        self.view.plot_original_data(self.X, self.y_true)
    
    def _apply_elbow_method(self) -> None:
        """Apply elbow method to suggest optimal K."""
        logger.info("Step 3: Applying elbow method")
        elbow = ElbowMethod(self.config)
        k_range, inertias = elbow.calculate(self.X)
        self.view.plot_elbow_method(
            k_range,
            inertias,
            optimal_k=self.config.kmeans_n_clusters
        )
    
    def _apply_kmeans(self) -> None:
        """Apply K-Means clustering algorithm."""
        logger.info("Step 4: Applying K-Means (main algorithm)")
        self.kmeans_model = KMeansModel(self.config)
        kmeans_labels = self.kmeans_model.fit(self.X)
        kmeans_labels, kmeans_centroids = self.kmeans_model.get_results()
        self.view.plot_kmeans_result(self.X, kmeans_labels, kmeans_centroids)
    
    def _apply_dbscan(self) -> None:
        """Apply DBSCAN clustering algorithm."""
        logger.info("Step 5: Applying DBSCAN (optional)")
        self.dbscan_model = DBSCANModel(self.config)
        dbscan_labels = self.dbscan_model.fit(self.X)
        self.view.plot_dbscan_result(self.X, dbscan_labels)
    
    def _apply_hierarchical_clustering(self) -> None:
        """Apply hierarchical clustering algorithm."""
        logger.info("Step 6: Applying hierarchical clustering (optional)")
        self.hierarchical_model = HierarchicalModel(self.config)
        hierarchical_labels, linkage_matrix = self.hierarchical_model.fit(self.X)
        self.view.plot_dendrogram(linkage_matrix)
    
    def _print_conclusions(self) -> None:
        """Print interpretation of clustering results."""
        logger.info("Step 7: Generating conclusions")
        
        if self.kmeans_model is None or self.dbscan_model is None or self.hierarchical_model is None:
            raise ValueError("Models must be trained before printing conclusions")
        
        kmeans_labels, _ = self.kmeans_model.get_results()
        dbscan_labels = self.dbscan_model.get_results()
        hierarchical_labels, _ = self.hierarchical_model.get_results()
        
        print("\n" + "="*70)
        print("INTERPRETACION DE RESULTADOS")
        print("="*70)
        
        print("\nK-MEANS:")
        print(f"   - Clusters encontrados: {len(set(kmeans_labels))}")
        print(f"   - Total de puntos clasificados: {len(kmeans_labels)}")
        print("   - Interpretacion: K-Means agrupo los puntos en 3 clusters")
        print("     bien definidos, cada uno con su centroide representativo.")
        
        n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
        n_noise = list(dbscan_labels).count(-1)
        print("\nDBSCAN:")
        print(f"   - Clusters encontrados: {n_clusters_dbscan}")
        print(f"   - Puntos de ruido (outliers): {n_noise}")
        print("   - Interpretacion: DBSCAN identifico clusters de densidad,")
        print("     marcando puntos anomalos como ruido.")
        
        print("\nCLUSTERING JERARQUICO:")
        print(f"   - Clusters formados: {len(set(hierarchical_labels))}")
        print("   - Interpretacion: El dendrograma muestra como se agruparon")
        print("     los puntos de forma jerarquica, desde puntos individuales")
        print("     hasta clusters grandes.")
        
        print("\n" + "="*70)
        print("DEMOSTRACION COMPLETADA - LISTO PARA EL VIDEO")
        print("="*70 + "\n")
    
    def _display_all_plots(self) -> None:
        """Display all generated visualizations."""
        logger.info("Displaying all visualizations")
        self.view.show_all_plots()

