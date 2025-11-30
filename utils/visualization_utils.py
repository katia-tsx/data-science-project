"""
Utilities for visualization configuration.
"""
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple


def setup_plot_style(figure_size: Tuple[int, int] = (12, 8), 
                     font_size: int = 10,
                     style: str = 'whitegrid') -> None:
    """
    Configure matplotlib and seaborn style settings.
    
    Args:
        figure_size: Default figure size (width, height)
        font_size: Default font size
        style: Seaborn style to use
    """
    sns.set_style(style)
    plt.rcParams['figure.figsize'] = figure_size
    plt.rcParams['font.size'] = font_size
    plt.rcParams['figure.dpi'] = 100

