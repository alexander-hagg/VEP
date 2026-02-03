"""
Noah's Original Feature Extractor (33 Features)
================================================

This module provides Noah's exact feature extraction methodology from his thesis.
Uses sequence alignment (BLOSUM62) to map mouse sequences to human PDB structure (6BQN).

Feature Breakdown (33 total):
-----------------------------
1. **Amino Acid Properties** (16 features):
   - wildtype_aa_{hydrophobicity, net_charge, molecular_weight, polarity,
                  bulkiness, flexibility, alpha_helix_propensity, beta_sheet_propensity}
   - variant_aa_{same 8 properties}

2. **Amino Acid Property Changes** (8 features):
   - aa_{property}_change for each of the 8 properties above

3. **Evolutionary Conservation** (1 feature):
   - blosum62_score: Substitution score from BLOSUM62 matrix

4. **Positional** (1 feature):
   - aligned_position: Position in multiple sequence alignment

5. **Structural from PDB 6BQN** (7 features):
   - ss_dssp: Secondary structure from DSSP
   - rsa: Relative Solvent Accessibility (#2 most important feature)
   - cbeta_density: C-beta atoms within 10Å (#1 most important feature)
   - b_factor: Temperature factor/atomic mobility (#7 most important)
   - is_unmappable: Binary indicator (1=not in PDB)
   - ss_mmcif, ss_mmcif_sheet: Secondary structure from mmCIF (excluded as metadata)

Sequence Alignment Methodology:
-------------------------------
Noah uses BioPython PairwiseAligner with BLOSUM62 matrix to align:
- Human sequences → Human PDB 6BQN (chains A/B/C for alpha/beta/gamma)
- Mouse sequences → Human PDB 6BQN (via alignment)

This achieves:
- 100% alignment for all species/subunit combinations
- 81.6% mappable positions (275/337) in Noah's dataset
- 70.9% mappable positions (344/485) in Extended dataset

Imputation Strategy:
-------------------
For unmappable positions (loops/terminals not in PDB):
- rsa = 1.0 (fully solvent-exposed, typical for disordered regions)
- cbeta_density = 0 (low packing density, typical for loops)
- b_factor = chain median

Reference:
---------
Noah Plingen (2024). "Variant Effect Prediction for ENaC Mutations"
Master's Thesis, University of Amsterdam
"""

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Import from internal noah_features package (moved from archive)
from vep.features.noah_features import NoahFeatureExtractor


class NoahOriginalFeatureEncoder(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible encoder for Noah's original 31 features.
    
    Wraps the refactored NoahFeatureExtractor to ensure exact reproducibility.
    Uses alignment-based approach for mouse→human PDB mapping.
    
    Parameters
    ----------
    drop_metadata : bool, default=True
        Whether to drop non-feature columns (ss_mmcif, ss_mmcif_sheet, pathology)
        that have poor coverage (65-88% missing) or are metadata
    
    Attributes
    ----------
    feature_names_ : list of str
        Names of extracted features
    n_features_ : int
        Number of features (should be 33 when drop_metadata=True)
    
    Examples
    --------
    >>> encoder = NoahOriginalFeatureEncoder()
    >>> X_train = encoder.fit_transform(df_train)
    >>> y_train = encoder.get_labels(df_train)
    >>> print(f"Features: {encoder.n_features_}")
    Features: 33
    
    Notes
    -----
    Coverage statistics:
    - Noah's dataset (337): 81.6% mappable (275/337)
    - Extended dataset (485): 70.9% mappable (344/485)
    
    Unmappable positions are typically:
    - N/C-terminal regions outside PDB structure
    - Disordered loops with missing density
    - Regions not crystallized in 6BQN
    """
    
    def __init__(self, drop_metadata: bool = True):
        if not isinstance(drop_metadata, bool):
            raise TypeError(f"drop_metadata must be bool, got {type(drop_metadata)}")
        
        self.drop_metadata = drop_metadata
        self.extractor = None
        self.feature_names_ = None
        self.n_features_ = None
        self._fitted = False
    
    def fit(self, X: pd.DataFrame, y=None) -> 'NoahOriginalFeatureEncoder':
        """
        Initialize Noah's feature extractor.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input mutation data with columns:
            - species, protein_subunit, mutation_position, wildtype_aa, mutant_aa, effect
        y : array-like, optional
            Target labels (ignored, present for sklearn compatibility)
        
        Returns
        -------
        self
            Fitted encoder
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be pd.DataFrame, got {type(X)}")
        
        required_cols = ['species', 'protein_subunit', 'mutation_position', 
                        'wildtype_aa']
        # Accept either mutant_aa or variant_aa
        if 'mutant_aa' not in X.columns and 'variant_aa' not in X.columns:
            raise ValueError("Missing required column: 'mutant_aa' or 'variant_aa'")
        missing_cols = [col for col in required_cols if col not in X.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Initialize Noah's FeatureExtractor (from internal package)
        self.extractor = NoahFeatureExtractor(verbose=False)
        self._fitted = True
        
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Extract features using Noah's code.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input mutation data
        
        Returns
        -------
        np.ndarray
            Feature matrix of shape (n_samples, n_features)
            
        Raises
        ------
        RuntimeError
            If encoder not fitted
        TypeError
            If X is not a DataFrame
        """
        if not self._fitted:
            raise RuntimeError("Encoder must be fitted before transform. Call fit() first.")
        
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be pd.DataFrame, got {type(X)}")
        
        # Extract features using Noah's code
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Suppress BioPython warnings
            features_df = self.extractor.fit_transform(X.copy())
        
        # Encode categorical ss_dssp feature
        # H=helix, E=sheet, T=turn, S=bend, -=loop/coil, nan=unmappable
        if 'ss_dssp' in features_df.columns:
            ss_map = {'H': 0, 'E': 1, 'T': 2, 'S': 3, '-': 4}
            features_df['ss_dssp'] = features_df['ss_dssp'].map(ss_map).fillna(-1).astype(int)
        
        # Impute any remaining NaNs (from unmappable positions or missing data)
        # Use Noah's imputation strategy from configs/globals.py
        # Note: Noah's original code already imputes b_factor with chain median from PDB 6BQN,
        # so remaining NaNs here should be extremely rare edge cases.
        if features_df.isnull().any().any():
            # Fill structural features with domain knowledge defaults
            if 'rsa' in features_df.columns:
                features_df['rsa'] = features_df['rsa'].fillna(1.0)  # Fully exposed (typical for disordered regions)
            if 'cbeta_density' in features_df.columns:
                features_df['cbeta_density'] = features_df['cbeta_density'].fillna(0.0)  # Low packing (typical for loops)
            if 'b_factor' in features_df.columns:
                # Use fixed value: approximate median B-factor from PDB 6BQN chains A/B/C (~140-147)
                # This avoids computing from batch which would be minor data leakage
                features_df['b_factor'] = features_df['b_factor'].fillna(145.0)
            
            # Fill any remaining NaNs with 0 (conservative, avoids batch-dependent imputation)
            for col in features_df.columns:
                if features_df[col].isnull().any():
                    if pd.api.types.is_numeric_dtype(features_df[col]):
                        features_df[col] = features_df[col].fillna(0.0)
        
        # Define metadata columns to exclude
        metadata_cols = ['species', 'protein_subunit', 'mutation_position', 
                        'wildtype_aa', 'variant_aa', 'effect', 'measuring_technique',
                        # Additional metadata columns in cleaned/extended dataset
                        'oid', 'modification_type', 'pathology', 'pmid', 'entry_by', 'is_correct']
        
        # Optionally drop poor-coverage/metadata features
        drop_cols = metadata_cols.copy()
        if self.drop_metadata:
            # Drop features with poor coverage or that are metadata:
            # - pathology: 88% missing (not a feature, just metadata)
            # - ss_mmcif: 65% missing (mmCIF secondary structure annotation)
            # - ss_mmcif_sheet: 87% missing (sheet subtype from mmCIF)
            drop_cols.extend(['pathology', 'ss_mmcif', 'ss_mmcif_sheet'])
        
        # Get feature columns
        feature_cols = [col for col in features_df.columns if col not in drop_cols]
        
        # Store feature info
        self.feature_names_ = feature_cols
        self.n_features_ = len(feature_cols)
        
        # Convert to numpy array
        X_features = features_df[feature_cols].values
        
        return X_features
    
    def fit_transform(self, X: pd.DataFrame, y=None, **kwargs) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input mutation data
        y : array-like, optional
            Target labels (ignored)
        **kwargs
            Additional arguments (ignored for sklearn API compatibility)
        
        Returns
        -------
        np.ndarray
            Feature matrix
        """
        return self.fit(X, y).transform(X)
    
    def get_labels(self, X: pd.DataFrame, label_col: str = 'effect') -> np.ndarray:
        """
        Extract and encode labels from DataFrame.
        
        Parameters
        ----------
        X : pd.DataFrame
            Data with label column
        label_col : str, default='effect'
            Name of label column
        
        Returns
        -------
        np.ndarray
            Integer-encoded labels:
            - 0: loss-of-function
            - 1: no-net-effect
            - 2: gain-of-function
        
        Raises
        ------
        ValueError
            If label column missing or contains unknown values
        TypeError
            If X is not a DataFrame
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be pd.DataFrame, got {type(X)}")
        
        if not isinstance(label_col, str):
            raise TypeError(f"label_col must be str, got {type(label_col)}")
        
        if label_col not in X.columns:
            raise ValueError(f"Label column '{label_col}' not found in DataFrame")
        
        # Check if already encoded as integers
        if pd.api.types.is_integer_dtype(X[label_col]):
            labels = X[label_col].values
            # Validate range
            if not np.all(np.isin(labels, [0, 1, 2])):
                invalid = np.unique(labels[~np.isin(labels, [0, 1, 2])])
                raise ValueError(f"Labels must be 0, 1, or 2, got: {invalid}")
            return labels.astype(int)
        
        # Otherwise map string labels
        label_map = {
            'loss-of-function': 0,
            'no-net-effect': 1,
            'gain-of-function': 2,
        }
        
        labels = X[label_col].map(label_map)
        
        if labels.isna().any():
            invalid = X[label_col][labels.isna()].unique()
            raise ValueError(f"Unknown effect labels: {invalid}")
        
        return labels.values.astype(int)
    
    def get_feature_info(self) -> dict:
        """
        Get detailed information about extracted features.
        
        Returns
        -------
        dict
            Feature group breakdown with counts and names:
            - total_features: int
            - groups: dict mapping group name to {count, features}
        
        Examples
        --------
        >>> info = encoder.get_feature_info()
        >>> print(info['total_features'])
        33
        >>> print(info['groups']['structural']['count'])
        5
        """
        if not self._fitted or self.feature_names_ is None:
            return {
                'total_features': 0,
                'groups': {},
                'message': 'Encoder not fitted yet. Call fit() first.'
            }
        
        feature_groups = {
            'aa_properties_wildtype': [f for f in self.feature_names_ if f.startswith('wildtype_aa_')],
            'aa_properties_variant': [f for f in self.feature_names_ if f.startswith('variant_aa_')],
            'aa_property_changes': [f for f in self.feature_names_ if f.startswith('aa_') and f.endswith('_change')],
            'evolutionary': [f for f in self.feature_names_ if 'blosum' in f or 'pam' in f],
            'positional': [f for f in self.feature_names_ if 'position' in f],
            'structural': [f for f in self.feature_names_ if f in ['ss_dssp', 'rsa', 'cbeta_density', 'b_factor', 'is_unmappable']],
        }
        
        return {
            'total_features': self.n_features_,
            'groups': {
                group: {'count': len(feats), 'features': feats}
                for group, feats in feature_groups.items()
                if len(feats) > 0
            }
        }


class CombinedFeatureEncoder(BaseEstimator, TransformerMixin):
    """
    Combined Feature Encoder (68 features)
    ======================================
    
    Combines features from both:
    - EngineeredFeatureEncoder (37 features): Our domain-driven features
    - NoahOriginalFeatureEncoder (31 features): Noah's exact thesis features
    
    This provides the most comprehensive feature set by combining:
    - Our 8 AA properties (normalized) with Noah's 8 properties (different normalization)
    - Both structural feature calculations
    - BLOSUM scores from both approaches
    - Position features from both
    
    Total: 68 features (37 + 31)
    
    Note: Some features may be correlated/redundant, but this allows the model
    to learn which representation is most useful.
    """
    
    def __init__(self):
        """Initialize combined encoder."""
        from vep.features.engineered import EngineeredFeatureEncoder
        
        self._engineered_encoder = EngineeredFeatureEncoder()
        self._noah_encoder = NoahOriginalFeatureEncoder()
        self._fitted = False
        self.n_features_ = None
        self.feature_names_ = None
    
    def fit(self, X: pd.DataFrame, y=None) -> 'CombinedFeatureEncoder':
        """
        Fit both encoders to the data.
        
        Parameters
        ----------
        X : pd.DataFrame
            Mutation data with required columns
        y : array-like, optional
            Ignored, present for sklearn API compatibility
        
        Returns
        -------
        CombinedFeatureEncoder
            Fitted encoder
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be pd.DataFrame, got {type(X)}")
        
        # Fit both encoders using fit_transform to ensure n_features_ is set
        _ = self._engineered_encoder.fit_transform(X, y)
        _ = self._noah_encoder.fit_transform(X, y)
        
        # Calculate total features
        self.n_features_ = self._engineered_encoder.n_features_ + self._noah_encoder.n_features_
        
        # Combine feature names with prefixes to avoid collision
        engineered_names = [f"eng_{name}" for name in self._engineered_encoder.get_feature_names_out()]
        noah_names = [f"noah_{name}" for name in self._noah_encoder.feature_names_]
        self.feature_names_ = engineered_names + noah_names
        
        self._fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data using both encoders and concatenate.
        
        Parameters
        ----------
        X : pd.DataFrame
            Mutation data
        
        Returns
        -------
        np.ndarray
            Combined feature matrix (n_samples, 68)
        """
        if not self._fitted:
            raise RuntimeError("Encoder not fitted. Call fit() first.")
        
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be pd.DataFrame, got {type(X)}")
        
        # Transform with both encoders
        X_engineered = self._engineered_encoder.transform(X)
        X_noah = self._noah_encoder.transform(X)
        
        # Concatenate horizontally
        return np.hstack([X_engineered, X_noah])
    
    def fit_transform(self, X: pd.DataFrame, y=None, **kwargs) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Get output feature names."""
        if self.feature_names_ is None:
            raise RuntimeError("Encoder not fitted. Call fit() first.")
        return self.feature_names_
    
    def get_labels(self, X: pd.DataFrame, label_col: str = 'effect') -> np.ndarray:
        """
        Extract and encode labels from DataFrame.
        
        Delegates to NoahOriginalFeatureEncoder's implementation.
        """
        return self._noah_encoder.get_labels(X, label_col)
    
    def get_feature_info(self) -> dict:
        """
        Get detailed information about combined features.
        
        Returns
        -------
        dict
            Feature breakdown showing contributions from each encoder
        """
        if not self._fitted:
            return {
                'total_features': 0,
                'message': 'Encoder not fitted yet. Call fit() first.'
            }
        
        return {
            'total_features': self.n_features_,
            'engineered_features': self._engineered_encoder.n_features_,
            'noah_features': self._noah_encoder.n_features_,
            'groups': {
                'engineered': {
                    'count': self._engineered_encoder.n_features_,
                    'description': 'Our domain-driven features (AA props, BLOSUM, structural, position, subunit, species)'
                },
                'noah_original': {
                    'count': self._noah_encoder.n_features_,
                    'description': "Noah's thesis features (AA props, changes, BLOSUM62, aligned position, PDB structural)"
                }
            }
        }
