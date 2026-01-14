"""
VEP-ENaC: Variant Effect Prediction for Epithelial Sodium Channel mutations.

This package provides tools for predicting the functional effects of mutations
in ENaC (Epithelial Sodium Channel) subunits using machine learning.

Two complementary approaches are implemented:
1. Domain-driven: Engineered features from protein properties and structure
2. Data-driven: Sequence-based encodings learned by models

Modules:
    config: Global configuration and constants
    data: Data loading, cleaning, and encoding
    features: Feature extraction (amino acid properties, structural, evolutionary)
    models: Model definitions (classical ML, neural networks, Gaussian processes)
    training: Training pipelines, cross-validation, hyperparameter optimization

Example usage:
    from vep import Config
    from vep.data import load_mutation_data, get_encoder
    from vep.models import get_model
    from vep.training import nested_cross_validation
    
    # Load data
    df = load_mutation_data()
    
    # Encode features
    encoder = get_encoder('fullseq')
    X = encoder.fit_transform(df)
    y = encoder.get_labels(df)
    
    # Run nested CV
    results = nested_cross_validation(X, y, model_name='svm_rbf')
"""

__version__ = "1.0.0"
__author__ = "Noah Plingen, Alexander Schelle"

from vep.config import Config, get_config

# Lazy imports to avoid circular dependencies
def __getattr__(name):
    """Lazy import for submodules."""
    if name == 'data':
        from vep import data
        return data
    elif name == 'models':
        from vep import models
        return models
    elif name == 'training':
        from vep import training
        return training
    elif name == 'features':
        from vep import features
        return features
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'Config',
    'get_config',
    '__version__',
    'data',
    'models',
    'training',
    'features',
]
