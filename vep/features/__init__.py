"""Feature extraction for VEP.

Three encoders, all scikit-learn transformers over the curated variant frame:

- :class:`~vep.features.engineered.EngineeredFeatureEncoder` — 37 domain-driven
  columns (amino-acid scales for wildtype, variant and their difference, BLOSUM62,
  a few structural lookups, sequence metadata).
- :class:`~vep.features.noah_original.NoahOriginalFeatureEncoder` — 31 columns,
  the extractor from the thesis this study continues.
- :class:`~vep.features.noah_original.CombinedFeatureEncoder` — 50 columns:
  both of the above with the 18 duplicated engineered columns dropped.

:mod:`vep.features.groups` holds the three-way partition of the combined encoding
that the ablation removes one group at a time.

The plain encodings (``ordinal``, ``onehot``, ``fullseq``) live in
:mod:`vep.data.encoders`, not here.
"""

from vep.features.engineered import EngineeredFeatureEncoder
from vep.features.noah_original import CombinedFeatureEncoder, NoahOriginalFeatureEncoder

__all__ = [
    'CombinedFeatureEncoder',
    'EngineeredFeatureEncoder',
    'NoahOriginalFeatureEncoder',
]
