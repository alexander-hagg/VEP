"""
Data loading, cleaning, and encoding modules.

This subpackage provides:
- loader: Unified data loading with caching
- cleaning: Data cleaning and standardization
- encoders: Multiple encoding strategies (ordinal, one-hot, full sequence, engineered)
"""

from vep.data.loader import (
    load_mutation_data,
    load_wildtype_sequences,
    get_dataset,
)
from vep.data.encoders import (
    OrdinalEncoder,
    OneHotEncoder,
    FullSequenceEncoder,
    get_encoder,
)

__all__ = [
    'load_mutation_data',
    'load_wildtype_sequences',
    'get_dataset',
    'OrdinalEncoder',
    'OneHotEncoder',
    'FullSequenceEncoder',
    'get_encoder',
]
