"""
Noah's Feature Extraction Package
=================================

This package provides Noah Plingen's feature extraction methodology from his thesis.
It extracts 31 features combining:
- Amino acid properties from AAIndex
- Property changes (variant - wildtype)
- BLOSUM62 evolutionary scores
- Aligned positions from MSA
- Structural features from the template selected by PDB_ID

The package is self-contained and does not depend on external code paths.
"""

from vep.features.noah_features.feature_extractor import NoahFeatureExtractor
from vep.features.noah_features.config import (
    FILL_VALUES,
    FEATURE_ORDER,
    PDB_ID,
    UNIPROT_IDS,
    SUBUNIT_TO_CHAIN,
    MAX_ASA,
)

__all__ = [
    'NoahFeatureExtractor',
    'FILL_VALUES',
    'FEATURE_ORDER',
    'PDB_ID',
    'UNIPROT_IDS',
    'SUBUNIT_TO_CHAIN',
    'MAX_ASA',
]
