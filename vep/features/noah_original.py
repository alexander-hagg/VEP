"""
Noah's original feature extractor (31 features).

Wraps :class:`vep.features.noah_features.NoahFeatureExtractor`, which aligns the
mouse sequences onto the human template with BLOSUM62 and reads the structural
columns from the selected PDB/mmCIF. ``NoahOriginalFeatureEncoder`` is the
scikit-learn interface; ``CombinedFeatureEncoder`` adds the engineered features
and drops the duplicates.

Feature breakdown (31 total):
-----------------------------
1. Amino acid properties (16): wildtype and variant values for hydrophobicity,
   net charge, molecular weight, polarity, bulkiness, flexibility, alpha-helix
   and beta-sheet propensity.
2. Property changes (8): variant minus wildtype for each of the eight above.
3. Evolutionary conservation (1): blosum62_score.
4. Positional (1): aligned_position in the MSA.
5. Structural (5): ss_dssp, rsa, cbeta_density, b_factor, is_unmappable.

Two further mmCIF columns (ss_mmcif, ss_mmcif_sheet) are extracted but dropped:
they duplicate ``ss_dssp`` and cover 65-88% of rows at best.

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

        # Note: ss_dssp is already integer-encoded (H=0, B=1, E=2, G=3, I=4, T=5,
        # S=6, -=7) by NoahFeatureExtractor.transform() in feature_extractor.py.
        # Do NOT re-encode here — applying string keys to integer values would
        # produce all-NaN and corrupt the feature.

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
        31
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
    Combined Feature Encoder (50 deduplicated features)
    ===================================================

    Combines features from both:
    - EngineeredFeatureEncoder (37 features): Our domain-driven features
    - NoahOriginalFeatureEncoder (31 features): Noah's exact thesis features

    Eighteen ``eng_`` columns duplicate a ``noah_`` column and are dropped:
    both pipelines compute RSA, B-factor, raw BLOSUM62, and five amino-acid
    scales (hydrophobicity, polarity, molecular weight, charge, secondary
    structure preference) for wildtype, variant and the difference. The
    ``noah_`` column wins in every pair, because it is the raw value rather than
    a rescaled one. :data:`DUPLICATE_OF` names both sides of each pair, and
    :meth:`fit` fails if a name on either side disappears — a silent change of
    the column count is exactly the kind of drift the manuscript numbers cannot
    survive.

    Final: 50 features (19 eng_ + 31 noah_), partitioned by
    :mod:`vep.features.groups` into 33 physicochemical, 8 structural and 9
    sequential/evolutionary columns.
    """

    # eng_ column -> the noah_ column that supersedes it.
    DUPLICATE_OF: dict[str, str] = {
        "eng_rsa": "noah_rsa",
        "eng_bfactor": "noah_b_factor",
        "eng_blosum_score": "noah_blosum62_score",
        **{
            f"eng_{prefix}_{prop}": f"noah_{noah_prefix}_{scale}"
            for prefix, noah_prefix in (("wt", "wildtype_aa"), ("mt", "variant_aa"))
            for prop, scale in (
                ("hydrophobicity", "hydrophobicity"),
                ("polarity", "polarity"),
                ("molecular_weight", "molecular_weight"),
                ("charge", "net_charge"),
                ("secondary_structure_preference", "alpha_helix_propensity"),
            )
        },
        **{
            f"eng_diff_{prop}": f"noah_aa_{scale}_change"
            for prop, scale in (
                ("hydrophobicity", "hydrophobicity"),
                ("polarity", "polarity"),
                ("molecular_weight", "molecular_weight"),
                ("charge", "net_charge"),
                ("secondary_structure_preference", "alpha_helix_propensity"),
            )
        },
    }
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

        # Combine feature names with prefixes to avoid collision
        engineered_names = [f"eng_{name}" for name in self._engineered_encoder.get_feature_names_out()]
        noah_names = [f"noah_{name}" for name in self._noah_encoder.feature_names_]
        all_names = engineered_names + noah_names

        # Drop the eng_ columns a noah_ column supersedes; refuse to continue if
        # either side of a documented pair has disappeared.
        missing_eng = sorted(set(self.DUPLICATE_OF) - set(engineered_names))
        missing_noah = sorted(set(self.DUPLICATE_OF.values()) - set(noah_names))
        if missing_eng or missing_noah:
            raise ValueError(
                "DUPLICATE_OF no longer matches the encoders: "
                f"engineered {missing_eng}, noah {missing_noah}"
            )
        drop_set = set(self.DUPLICATE_OF)
        self.feature_names_ = [n for n in all_names if n not in drop_set]

        # Calculate total features (after dedup)
        self.n_features_ = len(self.feature_names_)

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
            Combined feature matrix (n_samples, 50)
        """
        if not self._fitted:
            raise RuntimeError("Encoder not fitted. Call fit() first.")

        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be pd.DataFrame, got {type(X)}")

        # Transform with both encoders
        X_engineered = self._engineered_encoder.transform(X)
        X_noah = self._noah_encoder.transform(X)

        # Concatenate horizontally
        X_combined = np.hstack([X_engineered, X_noah])

        # Build full (pre-dedup) name list to find column indices to drop
        engineered_names = [f"eng_{name}" for name in self._engineered_encoder.get_feature_names_out()]
        noah_names = [f"noah_{name}" for name in self._noah_encoder.feature_names_]
        all_names = engineered_names + noah_names

        drop_set = set(self.DUPLICATE_OF)
        keep_idx = [i for i, n in enumerate(all_names) if n not in drop_set]
        return X_combined[:, keep_idx]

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

        from vep.features.groups import group_indices

        names = list(self.feature_names_ or [])
        groups = group_indices(names)
        return {
            'total_features': self.n_features_,
            'deduplicated': True,
            'dropped_duplicates': len(self.DUPLICATE_OF),
            'engineered_features_kept': sum(1 for n in self.feature_names_ if n.startswith('eng_')),
            'noah_features': sum(1 for n in self.feature_names_ if n.startswith('noah_')),
            'groups': {name: len(idxs) for name, idxs in groups.items()},
        }
