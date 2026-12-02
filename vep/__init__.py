"""
VEP-ENaC: variant effect prediction for epithelial sodium channel mutations.

This package implements the analysis in

    The Potential for Cross-Species Augmentation to Improve Class-Specific
    Variant Effect Prediction for Human Epithelial Sodium Channels

Modules:
    config: paths, seeds, label mapping, structure selection
    data: curated loader and the ordinal / one-hot / full-sequence encoders
    features: engineered (physicochemical, structural, evolutionary) features
    training.v3: the protocol the study reports — grouped nested CV, per-model
        class-imbalance dispatch, and the species-transfer / ablation runners

Example:

    from vep.data import load_mutation_data, get_encoder
    from vep.training.v3 import nested_cv_v3

    df = load_mutation_data(source="curated", use_flag_filter=True)
    X = get_encoder("fullseq").fit_transform(df)
"""

__version__ = "2.0.0"
__author__ = "Alexander Hagg, Noah Plingen"

from vep.config import Config, get_config

# Lazy imports to avoid circular dependencies
def __getattr__(name):
    """Lazy import for submodules."""
    if name == 'data':
        from vep import data
        return data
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
    'training',
    'features',
]
