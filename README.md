# Demostración de Clustering - Trabajo Final

Proyecto de demostración de algoritmos de clustering para la asignatura Fundamentos de Ciencia de Datos.

## Descripción

Este proyecto implementa una demostración completa de tres algoritmos de clustering:
- **K-Means** (algoritmo principal)
- **DBSCAN** (opcional)
- **Clustering Jerárquico** (opcional)

Incluye visualizaciones paso a paso y análisis de resultados para facilitar la explicación en un video demostrativo.

## Arquitectura

El proyecto está estructurado siguiendo el patrón **Modelo-Vista-Controlador (MVC)**:

```
.
├── clustering_demo.py      # Punto de entrada principal
├── config/                 # Configuración
│   ├── __init__.py
│   └── settings.py
├── models/                 # Modelos de datos y algoritmos
│   ├── __init__.py
│   ├── data_generator.py
│   ├── kmeans_model.py
│   ├── dbscan_model.py
│   ├── hierarchical_model.py
│   └── elbow_method.py
├── views/                  # Visualizaciones
│   ├── __init__.py
│   ├── base_view.py
│   └── clustering_view.py
├── controllers/            # Controladores
│   ├── __init__.py
│   └── clustering_controller.py
└── utils/                  # Utilidades
    ├── __init__.py
    ├── logger.py
    └── visualization_utils.py
```

## Instalación

1. Instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Uso

Ejecutar el script principal:

```bash
python clustering_demo.py
```

El script generará:
- Dataset sintético con 3 clusters
- Visualización del dataset original
- Gráfica del método del codo
- Resultados de K-Means con centroides
- Resultados de DBSCAN (con detección de ruido)
- Dendrograma del clustering jerárquico
- Interpretación de resultados en consola

## Configuración

Los parámetros pueden ajustarse modificando la clase `ClusteringConfig` en `config/settings.py`:

- Número de muestras
- Número de clusters
- Parámetros de los algoritmos
- Configuración de visualización

## Características

- Código limpio y bien estructurado
- Separación clara de responsabilidades (MVC)
- Type hints y docstrings completos
- Logging profesional
- Fácilmente extensible y mantenible
- Visualizaciones claras y profesionales

## Requisitos

- Python 3.7+
- numpy
- matplotlib
- seaborn
- scikit-learn
- scipy

## Autores

Grupo  4 de Fundamentos de Ciencia de Datos

