"""
Base view class for visualization components.
"""
from abc import ABC
import matplotlib.pyplot as plt
from typing import Tuple
from config.settings import ClusteringConfig


class BaseView(ABC):
    """
    Abstract base class for visualization components.
    
    Provides common functionality for all visualization classes
    and enforces a consistent interface.
    """
    
    def __init__(self, config: ClusteringConfig):
        """
        Initialize the base view.
        
        Args:
            config: Configuration object for visualization parameters
        """
        self.config = config
        self.figure_counter = 1
    
    def create_figure(self, figsize: Tuple[int, int] = None) -> plt.Figure:
        """
        Create a new matplotlib figure.
        
        Args:
            figsize: Figure size tuple. If None, uses config default.
            
        Returns:
            New matplotlib figure
        """
        if figsize is None:
            figsize = self.config.figure_size
        
        return plt.figure(self.figure_counter, figsize=figsize)
    
    def increment_figure_counter(self) -> None:
        """Increment the figure counter for the next plot."""
        self.figure_counter += 1
    
    def show_all_plots(self) -> None:
        """Display all generated plots."""
        plt.show()

