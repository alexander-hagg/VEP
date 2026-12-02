"""The three feature groups of the combined encoding.

The ablation removes one group at a time, and the manuscript reports the group
sizes (physicochemical 33, structural 8, sequential/evolutionary 9). Both facts
live here, in one place: :func:`vep.training.runner._build_feature_groups` and
:meth:`vep.features.noah_original.CombinedFeatureEncoder.get_feature_info`
delegate to :func:`group_indices` instead of restating the partition.

Assignment is by name pattern: a feature joins every group whose patterns
occur in its name. The patterns are disjoint in practice — ``test_protocol``
asserts that the three groups partition the 50 columns — so the groups double
as the ablation partition.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

PHYSICOCHEMICAL_PATTERNS: tuple[str, ...] = (
    "hydrophob",
    "polarity",
    "volume",
    "molecular_weight",
    "charge",
    "isoelectric",
    "aromaticity",
    "secondary_structure",
    "bulkiness",
    "flexibility",
    "net_charge",
    "helix_propensity",
    "sheet_propensity",
)

STRUCTURAL_PATTERNS: tuple[str, ...] = (
    "rsa",
    "bfactor",
    "b_factor",
    "dssp",
    "cbeta",
    "ss_dssp",
    "is_unmappable",
)

SEQUENTIAL_PATTERNS: tuple[str, ...] = (
    "blosum",
    "aligned_position",
    "position_normalized",
    "subunit_",
    "species_",
)

PATTERNS: Mapping[str, tuple[str, ...]] = {
    "physicochemical": PHYSICOCHEMICAL_PATTERNS,
    "structural": STRUCTURAL_PATTERNS,
    "sequential_evolutionary": SEQUENTIAL_PATTERNS,
}

# The counts the manuscript reports for the combined encoding.
PAPER_GROUP_COUNTS: Mapping[str, int] = {
    "physicochemical": 33,
    "structural": 8,
    "sequential_evolutionary": 9,
}


def group_indices(feature_names: Sequence[str]) -> Dict[str, List[int]]:
    """Return the column indices of each group, in ``PATTERNS`` order."""
    groups: Dict[str, List[int]] = {}
    for group, patterns in PATTERNS.items():
        groups[group] = [
            i for i, name in enumerate(feature_names) if any(p in name.lower() for p in patterns)
        ]
    return groups


def group_names(feature_names: Sequence[str]) -> Dict[str, List[str]]:
    """Return the column names of each group."""
    return {
        group: [feature_names[i] for i in idxs] for group, idxs in group_indices(feature_names).items()
    }


def unassigned(feature_names: Sequence[str]) -> List[str]:
    """Names that fall into no group — a sign a pattern is missing."""
    assigned = {i for idxs in group_indices(feature_names).values() for i in idxs}
    return [name for i, name in enumerate(feature_names) if i not in assigned]
