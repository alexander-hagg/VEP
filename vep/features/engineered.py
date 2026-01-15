"""
Engineered features following Noah's thesis approach.

This module extracts domain-driven features from mutation data:
- AAIndex properties (8 properties for wildtype and mutant AAs)
- Structural features (RSA, B-factor, DSSP from PDB 6BQN)
- BLOSUM62 substitution scores
- MSA positional features

Reference: Noah Plingen Master Thesis, 2024
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from vep.config import DATA_DIR


# =============================================================================
# AA PROPERTIES (AAIndex based)
# =============================================================================

# AAIndex property names used in Noah's thesis
AA_PROPERTIES = [
    'hydrophobicity',  # KYTJ820101
    'polarity',        # GRAR740102
    'volume',          # KRIW790103
    'molecular_weight',
    'charge',          # At pH 7
    'isoelectric_point',
    'aromaticity',     # Binary: 1 for F, W, Y, H
    'secondary_structure_preference',  # Helix/Sheet/Coil propensity
]

# Standard amino acid properties (hardcoded for reproducibility)
# Values normalized to [0, 1] range
AA_PROPERTY_TABLE = {
    'A': [0.62, 0.44, 0.21, 0.17, 0.50, 0.42, 0.00, 0.49],
    'C': [0.29, 0.40, 0.25, 0.23, 0.50, 0.36, 0.00, 0.35],
    'D': [0.05, 0.88, 0.30, 0.26, 0.00, 0.17, 0.00, 0.32],
    'E': [0.05, 0.92, 0.40, 0.29, 0.00, 0.22, 0.00, 0.67],
    'F': [1.00, 0.22, 0.54, 0.32, 0.50, 0.37, 1.00, 0.42],
    'G': [0.50, 0.48, 0.00, 0.14, 0.50, 0.41, 0.00, 0.13],
    'H': [0.40, 0.70, 0.43, 0.30, 0.75, 0.50, 1.00, 0.38],
    'I': [0.97, 0.14, 0.48, 0.26, 0.50, 0.41, 0.00, 0.56],
    'K': [0.05, 1.00, 0.52, 0.29, 1.00, 0.70, 0.00, 0.52],
    'L': [0.95, 0.14, 0.48, 0.26, 0.50, 0.41, 0.00, 0.61],
    'M': [0.74, 0.28, 0.48, 0.29, 0.50, 0.39, 0.00, 0.54],
    'N': [0.14, 0.82, 0.32, 0.26, 0.50, 0.37, 0.00, 0.28],
    'P': [0.38, 0.40, 0.29, 0.22, 0.50, 0.43, 0.00, 0.00],
    'Q': [0.14, 0.84, 0.42, 0.29, 0.50, 0.38, 0.00, 0.50],
    'R': [0.00, 0.98, 0.59, 0.35, 1.00, 0.82, 0.00, 0.50],
    'S': [0.33, 0.56, 0.18, 0.20, 0.50, 0.38, 0.00, 0.30],
    'T': [0.43, 0.52, 0.30, 0.23, 0.50, 0.38, 0.00, 0.36],
    'V': [0.86, 0.20, 0.36, 0.23, 0.50, 0.41, 0.00, 0.55],
    'W': [0.95, 0.34, 0.70, 0.40, 0.50, 0.40, 1.00, 0.45],
    'Y': [0.76, 0.44, 0.60, 0.36, 0.50, 0.38, 1.00, 0.40],
    'X': [0.50, 0.50, 0.40, 0.25, 0.50, 0.40, 0.00, 0.40],  # Unknown
}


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

# BLOSUM62 matrix (subset for 20 standard AAs)
BLOSUM62 = {
    ('A', 'A'): 4, ('A', 'C'): 0, ('A', 'D'): -2, ('A', 'E'): -1, ('A', 'F'): -2,
    ('A', 'G'): 0, ('A', 'H'): -2, ('A', 'I'): -1, ('A', 'K'): -1, ('A', 'L'): -1,
    ('A', 'M'): -1, ('A', 'N'): -2, ('A', 'P'): -1, ('A', 'Q'): -1, ('A', 'R'): -1,
    ('A', 'S'): 1, ('A', 'T'): 0, ('A', 'V'): 0, ('A', 'W'): -3, ('A', 'Y'): -2,
    ('C', 'C'): 9, ('C', 'D'): -3, ('C', 'E'): -4, ('C', 'F'): -2, ('C', 'G'): -3,
    ('C', 'H'): -3, ('C', 'I'): -1, ('C', 'K'): -3, ('C', 'L'): -1, ('C', 'M'): -1,
    ('C', 'N'): -3, ('C', 'P'): -3, ('C', 'Q'): -3, ('C', 'R'): -3, ('C', 'S'): -1,
    ('C', 'T'): -1, ('C', 'V'): -1, ('C', 'W'): -2, ('C', 'Y'): -2,
    ('D', 'D'): 6, ('D', 'E'): 2, ('D', 'F'): -3, ('D', 'G'): -1, ('D', 'H'): -1,
    ('D', 'I'): -3, ('D', 'K'): -1, ('D', 'L'): -4, ('D', 'M'): -3, ('D', 'N'): 1,
    ('D', 'P'): -1, ('D', 'Q'): 0, ('D', 'R'): -2, ('D', 'S'): 0, ('D', 'T'): -1,
    ('D', 'V'): -3, ('D', 'W'): -4, ('D', 'Y'): -3,
    ('E', 'E'): 5, ('E', 'F'): -3, ('E', 'G'): -2, ('E', 'H'): 0, ('E', 'I'): -3,
    ('E', 'K'): 1, ('E', 'L'): -3, ('E', 'M'): -2, ('E', 'N'): 0, ('E', 'P'): -1,
    ('E', 'Q'): 2, ('E', 'R'): 0, ('E', 'S'): 0, ('E', 'T'): -1, ('E', 'V'): -2,
    ('E', 'W'): -3, ('E', 'Y'): -2,
    ('F', 'F'): 6, ('F', 'G'): -3, ('F', 'H'): -1, ('F', 'I'): 0, ('F', 'K'): -3,
    ('F', 'L'): 0, ('F', 'M'): 0, ('F', 'N'): -3, ('F', 'P'): -4, ('F', 'Q'): -3,
    ('F', 'R'): -3, ('F', 'S'): -2, ('F', 'T'): -2, ('F', 'V'): -1, ('F', 'W'): 1,
    ('F', 'Y'): 3,
    ('G', 'G'): 6, ('G', 'H'): -2, ('G', 'I'): -4, ('G', 'K'): -2, ('G', 'L'): -4,
    ('G', 'M'): -3, ('G', 'N'): 0, ('G', 'P'): -2, ('G', 'Q'): -2, ('G', 'R'): -2,
    ('G', 'S'): 0, ('G', 'T'): -2, ('G', 'V'): -3, ('G', 'W'): -2, ('G', 'Y'): -3,
    ('H', 'H'): 8, ('H', 'I'): -3, ('H', 'K'): -1, ('H', 'L'): -3, ('H', 'M'): -2,
    ('H', 'N'): 1, ('H', 'P'): -2, ('H', 'Q'): 0, ('H', 'R'): 0, ('H', 'S'): -1,
    ('H', 'T'): -2, ('H', 'V'): -3, ('H', 'W'): -2, ('H', 'Y'): 2,
    ('I', 'I'): 4, ('I', 'K'): -3, ('I', 'L'): 2, ('I', 'M'): 1, ('I', 'N'): -3,
    ('I', 'P'): -3, ('I', 'Q'): -3, ('I', 'R'): -3, ('I', 'S'): -2, ('I', 'T'): -1,
    ('I', 'V'): 3, ('I', 'W'): -3, ('I', 'Y'): -1,
    ('K', 'K'): 5, ('K', 'L'): -2, ('K', 'M'): -1, ('K', 'N'): 0, ('K', 'P'): -1,
    ('K', 'Q'): 1, ('K', 'R'): 2, ('K', 'S'): 0, ('K', 'T'): -1, ('K', 'V'): -2,
    ('K', 'W'): -3, ('K', 'Y'): -2,
    ('L', 'L'): 4, ('L', 'M'): 2, ('L', 'N'): -3, ('L', 'P'): -3, ('L', 'Q'): -2,
    ('L', 'R'): -2, ('L', 'S'): -2, ('L', 'T'): -1, ('L', 'V'): 1, ('L', 'W'): -2,
    ('L', 'Y'): -1,
    ('M', 'M'): 5, ('M', 'N'): -2, ('M', 'P'): -2, ('M', 'Q'): 0, ('M', 'R'): -1,
    ('M', 'S'): -1, ('M', 'T'): -1, ('M', 'V'): 1, ('M', 'W'): -1, ('M', 'Y'): -1,
    ('N', 'N'): 6, ('N', 'P'): -2, ('N', 'Q'): 0, ('N', 'R'): 0, ('N', 'S'): 1,
    ('N', 'T'): 0, ('N', 'V'): -3, ('N', 'W'): -4, ('N', 'Y'): -2,
    ('P', 'P'): 7, ('P', 'Q'): -1, ('P', 'R'): -2, ('P', 'S'): -1, ('P', 'T'): -1,
    ('P', 'V'): -2, ('P', 'W'): -4, ('P', 'Y'): -3,
    ('Q', 'Q'): 5, ('Q', 'R'): 1, ('Q', 'S'): 0, ('Q', 'T'): -1, ('Q', 'V'): -2,
    ('Q', 'W'): -2, ('Q', 'Y'): -1,
    ('R', 'R'): 5, ('R', 'S'): -1, ('R', 'T'): -1, ('R', 'V'): -3, ('R', 'W'): -3,
    ('R', 'Y'): -2,
    ('S', 'S'): 4, ('S', 'T'): 1, ('S', 'V'): -2, ('S', 'W'): -3, ('S', 'Y'): -2,
    ('T', 'T'): 5, ('T', 'V'): 0, ('T', 'W'): -2, ('T', 'Y'): -2,
    ('V', 'V'): 4, ('V', 'W'): -3, ('V', 'Y'): -1,
    ('W', 'W'): 11, ('W', 'Y'): 2,
    ('Y', 'Y'): 7,
}


def get_blosum_score(aa1: str, aa2: str) -> int:
    """Get BLOSUM62 substitution score."""
    aa1, aa2 = aa1.upper(), aa2.upper()
    if (aa1, aa2) in BLOSUM62:
        return BLOSUM62[(aa1, aa2)]
    if (aa2, aa1) in BLOSUM62:
        return BLOSUM62[(aa2, aa1)]
    return 0  # Unknown


def extract_blosum_features(wt_aa: str, mut_aa: str) -> np.ndarray:
    """
    Extract BLOSUM62 features.
    
    Returns
    -------
    np.ndarray
        [blosum_score, normalized_score]
    """
    score = get_blosum_score(wt_aa, mut_aa)
    # Normalize: BLOSUM62 ranges roughly from -4 to 11
    normalized = (score + 4) / 15.0
    return np.array([score, normalized])


# =============================================================================
# STRUCTURAL FEATURES
# =============================================================================

def load_structural_features(subunit: str = 'alpha') -> dict:
    """
    Load precomputed structural features from PDB 6BQN.
    
    Parameters
    ----------
    subunit : str
        ENaC subunit: 'alpha', 'beta', 'gamma'
    
    Returns
    -------
    dict
        Position -> {rsa, bfactor, dssp, ...}
    """
    # Try to load from data directory
    structural_file = DATA_DIR / 'structural_features.json'
    
    if structural_file.exists():
        with open(structural_file, 'r') as f:
            data = json.load(f)
        return data.get(subunit, {})
    
    # Return empty dict if not available
    return {}


def extract_structural_features(
    position: int,
    subunit: str = 'alpha',
    structural_data: Optional[dict] = None,
) -> np.ndarray:
    """
    Extract structural features for a position.
    
    Parameters
    ----------
    position : int
        Residue position (1-indexed)
    subunit : str
        ENaC subunit
    structural_data : dict, optional
        Preloaded structural data
    
    Returns
    -------
    np.ndarray
        [rsa, bfactor, dssp_helix, dssp_sheet, dssp_coil]
    """
    if structural_data is None:
        structural_data = load_structural_features(subunit)
    
    pos_str = str(position)
    
    if pos_str in structural_data:
        data = structural_data[pos_str]
        return np.array([
            data.get('rsa', 0.5),
            data.get('bfactor', 0.5),
            data.get('dssp_helix', 0),
            data.get('dssp_sheet', 0),
            data.get('dssp_coil', 1),
        ])
    
    # Default values for unknown positions
    return np.array([0.5, 0.5, 0, 0, 1])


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
        self.max_position_ = 700  # Default
        self.feature_names_ = None
        self.n_features_ = None
        self._structural_data = {}
    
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
        
        # Load structural data if needed
        if self.include_structural:
            for subunit in ['alpha', 'beta', 'gamma']:
                self._structural_data[subunit] = load_structural_features(subunit)
        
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
        features = []
        
        for idx, row in X.iterrows():
            row_features = self._extract_row_features(row)
            features.append(row_features)
        
        return np.array(features)
    
    def _extract_row_features(self, row: pd.Series) -> np.ndarray:
        """Extract features for a single row."""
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
        
        # Structural
        if self.include_structural:
            struct_data = self._structural_data.get(subunit, {})
            struct_feats = extract_structural_features(position, subunit, struct_data)
            feat_list.append(struct_feats)
        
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
