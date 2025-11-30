"""
============================================================================
DEMOSTRACION DE CLUSTERING - TRABAJO FINAL
Fundamentos de Ciencia de Datos

Algoritmos implementados:
- K-Means (obligatorio, algoritmo principal)
- DBSCAN (opcional)
- Hierarchical Clustering (opcional)

Estructura: Modelo-Vista-Controlador (MVC)
============================================================================
"""
import warnings
from config.settings import ClusteringConfig
from controllers.clustering_controller import ClusteringController
from utils.logger import setup_logger
from utils.visualization_utils import setup_plot_style

warnings.filterwarnings('ignore')

logger = setup_logger(__name__)


def print_kmeans_explanation() -> None:
    """
    Print a brief explanation of the K-Means algorithm.
    Useful for reading during the video demonstration.
    """
    explanation = """
    ====================================================================
    EXPLICACION BREVE DEL ALGORITMO K-MEANS
    ====================================================================
    
    K-Means es un algoritmo de clustering NO SUPERVISADO que agrupa
    puntos de datos en K clusters predefinidos.
    
    PASOS DEL ALGORITMO:
    
    1. INICIALIZACION: Se seleccionan K puntos aleatorios como centroides
       iniciales.
    
    2. ASIGNACION: Cada punto se asigna al cluster del centroide mas cercano
       (usando distancia euclidiana).
    
    3. ACTUALIZACION: Se recalculan los centroides como el promedio de todos
       los puntos en cada cluster.
    
    4. ITERACION: Se repiten los pasos 2 y 3 hasta que los centroides no
       cambien (o cambien muy poco).
    
    VENTAJAS:
    - Rapido y eficiente
    - Facil de entender e implementar
    - Funciona bien con clusters esfericos
    
    DESVENTAJAS:
    - Requiere especificar K de antemano
    - Sensible a la inicializacion aleatoria
    - Asume clusters de forma esferica
    
    ====================================================================
    """
    print(explanation)


def main() -> None:
    """
    Main entry point of the clustering demonstration script.
    
    This function initializes the application, sets up visualization,
    and executes the complete clustering demonstration workflow.
    """
    logger.info("Initializing clustering demonstration application")
    
    print("\n" + "="*70)
    print("DEMOSTRACION DE CLUSTERING")
    print("Fundamentos de Ciencia de Datos - Trabajo Final")
    print("="*70 + "\n")
    
    print_kmeans_explanation()
    
    config = ClusteringConfig()
    setup_plot_style(
        figure_size=config.figure_size,
        font_size=config.font_size
    )
    
    controller = ClusteringController(config)
    controller.run_full_demo()
    
    print("\nScript ejecutado exitosamente. Revisa los graficos generados.")


if __name__ == "__main__":
    main()
