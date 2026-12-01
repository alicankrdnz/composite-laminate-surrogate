"""Deep-learning surrogate modelling of composite laminate failure.

Numerical ground truth (independent of any ML code):
    materials, laminate, clt, failure, analysis

Data and learning:
    dataset, preprocessing, models, training, evaluation

Design:
    optimization, visualization
"""

from .analysis import analyze_laminate, progressive_failure
from .laminate import Laminate, LaminateGenerator, symmetric
from .materials import MATERIALS, Lamina, get_material, material_at_vf

__all__ = ["analyze_laminate", "progressive_failure", "Laminate", "LaminateGenerator",
           "symmetric", "MATERIALS", "Lamina", "get_material", "material_at_vf"]
__version__ = "1.0.0"
