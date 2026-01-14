"""
Model definitions for VEP.

This subpackage provides:
- classical: Scikit-learn based models (LR, SVM, RF, LightGBM, KNN)
- neural: PyTorch neural networks
- registry: Model factory and hyperparameter spaces
"""

from vep.models.registry import (
    get_model,
    get_hyperparameter_space,
    AVAILABLE_MODELS,
    ModelConfig,
)

__all__ = [
    'get_model',
    'get_hyperparameter_space',
    'AVAILABLE_MODELS',
    'ModelConfig',
]
