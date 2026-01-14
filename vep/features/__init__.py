"""
Feature extraction for VEP.

This subpackage provides:
- Domain-driven features (Noah's thesis approach): AAIndex properties, structural, BLOSUM62
- Wrappers to use engineered features as sklearn encoders
"""

from vep.features.engineered import (
    EngineeredFeatureEncoder,
    extract_aa_properties,
    extract_structural_features,
    extract_blosum_features,
)

__all__ = [
    'EngineeredFeatureEncoder',
    'extract_aa_properties',
    'extract_structural_features',
    'extract_blosum_features',
]
