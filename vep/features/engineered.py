"""
Engineered features, created by Alexander Hagg.

This module extracts domain-driven features from mutation data:
- AAIndex properties (8 properties for wildtype and mutant AAs)
- Structural features (RSA, B-factor, DSSP from PDB 6BQN)
- BLOSUM62 substitution scores
- MSA positional features

Reference: Noah Plingen Master Thesis, 2024
Written by: Alexander Hagg, 2025
"""

import numpy as np
import pandas as pd
from aaindex import aaindex1
from Bio.Align import substitution_matrices as _subst_matrices
from sklearn.base import BaseEstimator, TransformerMixin

from vep.features.noah_features.structural_features import get_structural_features


# =============================================================================
# AA PROPERTIES (AAIndex based)
# =============================================================================

# 8 physicochemical scales used for Set A features.
# Each aaindex scale is min-max normalised to [0, 1] over the 20 standard AAs.
# The aromaticity column is a binary flag (F, W, Y, H = 1, all others = 0).
AA_PROPERTIES = [
    'hydrophobicity',              # EISD840101 — Eisenberg et al. (1984)
    'polarity',                    # GRAR740102 — Grantham (1974)
    'volume',                      # KRIW790103 — Krigbaum & Komoriya (1979)
    'molecular_weight',            # FASG760101 — Fasman (1976)
    'charge',                      # KLEP840101 — Klein et al. (1984)
    'isoelectric_point',           # ZIMJ680104 — Zimmerman et al. (1968)
    'aromaticity',                 # Binary: F, W, Y, H = 1, all others = 0
    'secondary_structure_preference',  # CHOP780201 — Chou & Fasman (1978) helix
]

# aaindex accession codes for each property (None = computed locally).
_AA_PROPERTY_ACCESSIONS: list[str | None] = [
    'EISD840101',  # hydrophobicity
    'GRAR740102',  # polarity
    'KRIW790103',  # volume
    'FASG760101',  # molecular_weight
    'KLEP840101',  # charge
    'ZIMJ680104',  # isoelectric_point
    None,          # aromaticity (binary)
    'CHOP780201',  # secondary_structure_preference
]

_STANDARD_AAS: list[str] = list('ACDEFGHIKLMNPQRSTVWY')
_AROMATIC_AAS: frozenset[str] = frozenset('FWYH')


def _build_aa_property_table() -> dict[str, list[float]]:
    """Build the AA property lookup table from aaindex at import time.

    Each scale is min-max normalised to [0, 1] over the 20 standard amino
    acids.  The unknown token 'X' receives the midpoint value 0.5 for every
    property.

    Returns
    -------
    dict[str, list[float]]
        Mapping from single-letter amino acid code to a list of 8 normalised
        property values (order matches ``AA_PROPERTIES``).
    """
    # Precompute normalised scales for all aaindex-backed properties
    normed: dict[str, dict[str, float]] = {}
    for acc in _AA_PROPERTY_ACCESSIONS:
        if acc is None:
            continue
        raw = {a: aaindex1[acc].values[a] for a in _STANDARD_AAS}
        mn, mx = min(raw.values()), max(raw.values())
        normed[acc] = {
            a: (raw[a] - mn) / (mx - mn) if mx != mn else 0.0
            for a in _STANDARD_AAS
        }

    table: dict[str, list[float]] = {}
    for aa in _STANDARD_AAS:
        row: list[float] = []
        for acc in _AA_PROPERTY_ACCESSIONS:
            if acc is None:  # aromaticity
                row.append(1.0 if aa in _AROMATIC_AAS else 0.0)
            else:
                row.append(normed[acc][aa])
        table[aa] = row

    # Unknown / gap token → midpoint of [0, 1] for every property
    table['X'] = [0.5] * len(AA_PROPERTIES)
    return table


# Built once at import time; treated as read-only thereafter.
AA_PROPERTY_TABLE: dict[str, list[float]] = _build_aa_property_table()


def get_aa_properties(aa: str) -> np.ndarray:
    """Get property vector for an amino acid."""
    aa = aa.upper()
    if aa in AA_PROPERTY_TABLE:
        return np.array(AA_PROPERTY_TABLE[aa])
    return np.array(AA_PROPERTY_TABLE['X'])  # Unknown


def extract_aa_properties(
    wt_aa: str,
    mut_aa: str,
    include_difference: bool = True,
) -> np.ndarray:
    """
    Extract AA property features.
    
    Parameters
    ----------
    wt_aa : str
        Wildtype amino acid (single letter)
    mut_aa : str
        Mutant amino acid (single letter)
    include_difference : bool
        Whether to include property differences
    
    Returns
    -------
    np.ndarray
        Feature vector:
        - 8 WT properties
        - 8 MT properties
        - 8 differences (if include_difference)
    """
    wt_props = get_aa_properties(wt_aa)
    mt_props = get_aa_properties(mut_aa)
    
    if include_difference:
        diff = mt_props - wt_props
        return np.concatenate([wt_props, mt_props, diff])
    return np.concatenate([wt_props, mt_props])


# =============================================================================
# BLOSUM62 FEATURES
# =============================================================================

# Canonical BLOSUM62 matrix loaded from Biopython at import time.
# Source: Bio.Align.substitution_matrices (Biopython ≥ 1.79), which ships the
# original Henikoff & Henikoff (1992) matrix distributed by NCBI.
BLOSUM62 = _subst_matrices.load("BLOSUM62")

# Normalisation bounds derived from the matrix itself — no hardcoded numbers.
_BLOSUM62_MIN: float = float(min(
    BLOSUM62[a, b] for a in _STANDARD_AAS for b in _STANDARD_AAS
))
_BLOSUM62_MAX: float = float(max(
    BLOSUM62[a, b] for a in _STANDARD_AAS for b in _STANDARD_AAS
))


def get_blosum_score(aa1: str, aa2: str) -> int:
    """Get BLOSUM62 substitution score."""
    aa1, aa2 = aa1.upper(), aa2.upper()
    try:
        return int(BLOSUM62[aa1, aa2])
    except (KeyError, IndexError):
        return 0  # Unknown / non-standard amino acid


def extract_blosum_features(wt_aa: str, mut_aa: str) -> np.ndarray:
    """
    Extract BLOSUM62 features.

    Returns
    -------
    np.ndarray
        [blosum_score, blosum_normalized]
        blosum_normalized is min-max scaled to [0, 1] over the 20 standard AAs.
    """
    score = get_blosum_score(wt_aa, mut_aa)
    normalized = (score - _BLOSUM62_MIN) / (_BLOSUM62_MAX - _BLOSUM62_MIN)
    return np.array([score, normalized])


# =============================================================================
# STRUCTURAL FEATURES
# =============================================================================

# DSSP secondary-structure code groups (IUPAC/BioPython convention)
_DSSP_HELIX_CODES: frozenset[str] = frozenset('HGI')  # alpha (H), 3-10 (G), pi (I)
_DSSP_SHEET_CODES: frozenset[str] = frozenset('EB')   # extended strand (E), beta-bridge (B)


def _dssp_to_flags(ss: object) -> tuple[float, float, float]:
    """Convert a DSSP single-letter code to (dssp_helix, dssp_sheet, dssp_coil) binary flags.

    Unmappable / missing entries (None, NaN, or any non-string) map to pure coil
    (0, 0, 1), consistent with the imputation strategy for disordered regions.
    """
    if ss is None or not isinstance(ss, str):
        return 0.0, 0.0, 1.0
    helix = 1.0 if ss in _DSSP_HELIX_CODES else 0.0
    sheet = 1.0 if ss in _DSSP_SHEET_CODES else 0.0
    coil  = 0.0 if (helix or sheet) else 1.0
    return helix, sheet, coil


# =============================================================================
# ENGINEERED FEATURE ENCODER (sklearn compatible)
# =============================================================================

class EngineeredFeatureEncoder(BaseEstimator, TransformerMixin):
    """
    Encoder that extracts domain-driven features following Noah's thesis.
    
    This encoder is designed to work with the same DataFrame format as
    the data-driven encoders, making direct comparison possible.
    
    Features extracted:
    - AA properties: 24 features (8 wt + 8 mt + 8 diff)
    - BLOSUM62: 2 features
    - Structural: 5 features (if available)
    - Position: 1 feature (normalized)
    - Subunit: 3 features (one-hot)
    - Species: 2 features (one-hot)
    
    Total: 35 basic, 37 with species, 40 with structural, 42 with all
    """
    
    n_aa_properties = 24  # 8 wt + 8 mt + 8 diff
    n_blosum = 2
    n_structural = 5
    n_position = 1
    n_subunit = 3  # one-hot
    n_species = 2  # one-hot (mouse, human, drop first)
    
    def __init__(
        self,
        include_structural: bool = True,
        include_blosum: bool = True,
        include_position: bool = True,
        include_subunit: bool = True,
        include_species: bool = True,
    ):
        """
        Parameters
        ----------
        include_structural : bool
            Include structural features (RSA, B-factor, DSSP)
        include_blosum : bool
            Include BLOSUM62 substitution score
        include_position : bool
            Include normalized position
        include_subunit : bool
            Include one-hot subunit encoding
        include_species : bool
            Include one-hot species encoding (mouse/human)
        """
        self.include_structural = include_structural
        self.include_blosum = include_blosum
        self.include_position = include_position
        self.include_subunit = include_subunit
        self.include_species = include_species
        
        # Computed during fit
        self.max_position_ = 700  # Default, overridden by fit()
        self.feature_names_ = None
        self.n_features_ = None
    
    def fit(self, X: pd.DataFrame, y=None) -> 'EngineeredFeatureEncoder':
        """
        Fit encoder to data.
        
        Parameters
        ----------
        X : pd.DataFrame
            Must have columns: wildtype_aa, variant_aa, mutation_position, (protein_subunit)
        y : ignored
        """
        # Determine max position for normalization
        if 'mutation_position' in X.columns:
            self.max_position_ = X['mutation_position'].max()
        elif 'position' in X.columns:
            self.max_position_ = X['position'].max()

        # Structural features are position → PDB lookups (no fit-time state needed);
        # they are computed per-batch in transform().

        # Compute feature count and names
        self._compute_feature_info()
        
        return self
    
    def _compute_feature_info(self) -> None:
        """Compute feature names and count."""
        names = []
        
        # AA properties
        for prefix in ['wt', 'mt', 'diff']:
            for prop in AA_PROPERTIES:
                names.append(f'{prefix}_{prop}')
        
        # BLOSUM
        if self.include_blosum:
            names.extend(['blosum_score', 'blosum_normalized'])
        
        # Structural
        if self.include_structural:
            names.extend(['rsa', 'bfactor', 'dssp_helix', 'dssp_sheet', 'dssp_coil'])
        
        # Position
        if self.include_position:
            names.append('position_normalized')
        
        # Subunit
        if self.include_subunit:
            names.extend(['subunit_alpha', 'subunit_beta', 'subunit_gamma'])
        
        # Species
        if self.include_species:
            names.extend(['species_mouse', 'species_human'])
        
        self.feature_names_ = names
        self.n_features_ = len(names)
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data to feature matrix.

        Parameters
        ----------
        X : pd.DataFrame
            Input data with required columns

        Returns
        -------
        np.ndarray
            Feature matrix (n_samples, n_features)
        """
        # Pre-compute structural features for all rows in a single PDB pass
        # (avoids re-loading the structure file for every row).
        struct_df: pd.DataFrame | None = None
        if self.include_structural:
            struct_df = get_structural_features(X)

        features = []
        for idx, row in X.iterrows():
            struct_row = struct_df.loc[idx] if struct_df is not None else None
            features.append(self._extract_row_features(row, struct_row))

        return np.array(features)
    
    def _extract_row_features(self, row: pd.Series, struct_row: pd.Series | None = None) -> np.ndarray:
        """Extract features for a single row.

        Parameters
        ----------
        row : pd.Series
            One row of the input DataFrame.
        struct_row : pd.Series or None
            Corresponding row from ``get_structural_features()`` output,
            or None if structural features are disabled / unavailable.
        """
        feat_list = []
        
        # Support both column naming conventions
        wt_aa = row.get('wildtype_aa', row.get('wt_aa', 'X'))
        mut_aa = row.get('variant_aa', row.get('mut_aa', 'X'))
        position = row.get('mutation_position', row.get('position', 0))
        subunit = row.get('protein_subunit', row.get('subunit', 'alpha'))
        if isinstance(subunit, str):
            subunit = subunit.lower()
        species = row.get('species', 'mouse')
        if isinstance(species, str):
            species = species.lower()
        
        # AA properties
        aa_feats = extract_aa_properties(wt_aa, mut_aa, include_difference=True)
        feat_list.append(aa_feats)
        
        # BLOSUM
        if self.include_blosum:
            blosum_feats = extract_blosum_features(wt_aa, mut_aa)
            feat_list.append(blosum_feats)
        
        # Structural — read from the pre-computed struct_row slice
        if self.include_structural:
            if struct_row is not None:
                rsa = struct_row.get('rsa', np.nan)
                rsa = 1.0 if (rsa is None or (isinstance(rsa, float) and np.isnan(rsa))) else float(rsa)
                b_factor = struct_row.get('b_factor', np.nan)
                b_factor = 0.0 if (b_factor is None or (isinstance(b_factor, float) and np.isnan(b_factor))) else float(b_factor)
                helix, sheet, coil = _dssp_to_flags(struct_row.get('ss_dssp'))
            else:
                # Fallback for unmappable / unavailable structural data
                rsa, b_factor, helix, sheet, coil = 1.0, 0.0, 0.0, 0.0, 1.0
            feat_list.append(np.array([rsa, b_factor, helix, sheet, coil]))
        
        # Position
        if self.include_position:
            pos_norm = position / self.max_position_ if self.max_position_ > 0 else 0
            feat_list.append(np.array([pos_norm]))
        
        # Subunit (one-hot)
        if self.include_subunit:
            subunit_oh = np.array([
                1 if subunit == 'alpha' else 0,
                1 if subunit == 'beta' else 0,
                1 if subunit == 'gamma' else 0,
            ])
            feat_list.append(subunit_oh)
        
        # Species (one-hot, drop first = rat/other)
        if self.include_species:
            species_oh = np.array([
                1 if species == 'mouse' else 0,
                1 if species == 'human' else 0,
            ])
            feat_list.append(species_oh)
        
        return np.concatenate(feat_list)
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> np.ndarray:
        """Fit and transform."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Get output feature names."""
        if self.feature_names_ is None:
            self._compute_feature_info()
        return self.feature_names_
    
    def get_labels(self, df: pd.DataFrame, label_col: str = 'effect') -> np.ndarray:
        """
        Extract and encode labels from DataFrame.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data with label column
        label_col : str
            Name of label column
        
        Returns
        -------
        np.ndarray
            Integer-encoded labels (0=loss, 1=no-net, 2=gain)
        """
        label_mapping = {
            'loss-of-function': 0,
            'no-net-effect': 1,
            'no effect': 1,
            'gain-of-function': 2,
        }
        
        labels = df[label_col].str.lower().str.strip()
        return labels.map(label_mapping).values.astype(np.int64)
