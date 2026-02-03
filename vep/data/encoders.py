"""
Encoding strategies for mutation data.

This module provides multiple encoding approaches:
1. OrdinalEncoder: Simple integer encoding of position + amino acids
2. OneHotEncoder: One-hot encoding of amino acids and species
3. FullSequenceEncoder: Complete mutant sequence encoding
4. EngineeredEncoder: Wrapper for Noah's feature extraction

All encoders follow a sklearn-like API with fit/transform methods.
"""

from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    OrdinalEncoder as SklearnOrdinalEncoder,
    OneHotEncoder as SklearnOneHotEncoder,
    StandardScaler,
    RobustScaler,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from vep.config import AA_TO_INT, AMINO_ACIDS


# =============================================================================
# BASE ENCODER
# =============================================================================

class BaseEncoder(ABC):
    """Abstract base class for all encoders."""
    
    def __init__(self, scale: bool = True, scaler_type: str = 'robust'):
        """
        Initialize encoder.
        
        Parameters
        ----------
        scale : bool
            Whether to scale numeric features
        scaler_type : str
            Type of scaler: 'standard' or 'robust'
        """
        self.scale = scale
        self.scaler_type = scaler_type
        self._fitted = False
        self._scaler = None
    
    @abstractmethod
    def fit(self, df: pd.DataFrame, wildtype_sequences: Optional[dict] = None) -> 'BaseEncoder':
        """Fit the encoder to data."""
        pass
    
    @abstractmethod
    def transform(self, df: pd.DataFrame, wildtype_sequences: Optional[dict] = None) -> np.ndarray:
        """Transform data using the fitted encoder."""
        pass
    
    def fit_transform(
        self, 
        df: pd.DataFrame, 
        wildtype_sequences: Optional[dict] = None
    ) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(df, wildtype_sequences)
        return self.transform(df, wildtype_sequences)
    
    def _get_scaler(self):
        """Get scaler instance based on configuration."""
        if self.scaler_type == 'standard':
            return StandardScaler()
        elif self.scaler_type == 'robust':
            return RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}")
    
    @property
    def n_features(self) -> int:
        """Number of output features."""
        raise NotImplementedError
    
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


# =============================================================================
# ORDINAL ENCODER
# =============================================================================

class OrdinalEncoder(BaseEncoder):
    """
    Ordinal encoding: position + integer-encoded amino acids.
    
    Output features:
    - mutation_position (scaled)
    - wildtype_aa (integer 1-20)
    - variant_aa (integer 1-20, or 0 for deletion/unknown)
    - species (0=human, 1=mouse)
    
    Total: 4 features
    """
    
    def __init__(self, scale: bool = True, scaler_type: str = 'robust'):
        super().__init__(scale, scaler_type)
        self._species_mapping = {'human': 0, 'mouse': 1}
        self._n_features = 4
    
    def fit(self, df: pd.DataFrame, wildtype_sequences: Optional[dict] = None) -> 'OrdinalEncoder':
        """Fit the encoder (learns scaling parameters)."""
        if self.scale:
            X = self._encode_raw(df)
            self._scaler = self._get_scaler()
            self._scaler.fit(X)
        self._fitted = True
        return self
    
    def transform(self, df: pd.DataFrame, wildtype_sequences: Optional[dict] = None) -> np.ndarray:
        """Transform data to ordinal encoding."""
        if not self._fitted:
            raise RuntimeError("Encoder not fitted. Call fit() first.")
        
        X = self._encode_raw(df)
        
        if self.scale and self._scaler is not None:
            X = self._scaler.transform(X)
        
        return X
    
    def _encode_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Create raw ordinal encoding without scaling."""
        n_samples = len(df)
        X = np.zeros((n_samples, 4), dtype=np.float32)
        
        # Position
        X[:, 0] = df['mutation_position'].values
        
        # Wildtype AA
        X[:, 1] = df['wildtype_aa'].apply(lambda x: AA_TO_INT.get(x, 0)).values
        
        # Variant AA
        if 'variant_aa' in df.columns:
            X[:, 2] = df['variant_aa'].apply(
                lambda x: AA_TO_INT.get(x, 0) if pd.notna(x) and x != '-' else 0
            ).values
        
        # Species
        X[:, 3] = df['species'].map(self._species_mapping).fillna(0).values
        
        return X
    
    @property
    def n_features(self) -> int:
        return self._n_features
    
    @property
    def feature_names(self) -> list[str]:
        return ['mutation_position', 'wildtype_aa', 'variant_aa', 'species']


# =============================================================================
# ONE-HOT ENCODER
# =============================================================================

class OneHotEncoder(BaseEncoder):
    """
    One-hot encoding: position + one-hot amino acids + species.
    
    Output features:
    - mutation_position (scaled): 1 feature
    - wildtype_aa (one-hot): 20 features
    - variant_aa (one-hot): 20 features (+ 1 for deletion/unknown)
    - species (one-hot): 2 features
    
    Total: ~43 features
    """
    
    def __init__(
        self, 
        scale: bool = True, 
        scaler_type: str = 'robust',
        include_unknown_aa: bool = True
    ):
        super().__init__(scale, scaler_type)
        self.include_unknown_aa = include_unknown_aa
        self._aa_encoder = None
        self._species_encoder = None
        self._position_scaler = None
        self._n_features = None
    
    def fit(self, df: pd.DataFrame, wildtype_sequences: Optional[dict] = None) -> 'OneHotEncoder':
        """Fit the encoder."""
        # Position scaler
        if self.scale:
            self._position_scaler = self._get_scaler()
            self._position_scaler.fit(df[['mutation_position']].values)
        
        # AA encoder
        aa_categories = list(AMINO_ACIDS)
        if self.include_unknown_aa:
            aa_categories = aa_categories + ['-']
        
        self._aa_encoder = SklearnOneHotEncoder(
            categories=[aa_categories, aa_categories],
            sparse_output=False,
            handle_unknown='ignore'
        )
        
        # Prepare AA data
        wt_aa = df['wildtype_aa'].fillna('-').values.reshape(-1, 1)
        var_aa = df['variant_aa'].fillna('-').values.reshape(-1, 1)
        aa_data = np.hstack([wt_aa, var_aa])
        self._aa_encoder.fit(aa_data)
        
        # Species encoder
        self._species_encoder = SklearnOneHotEncoder(
            categories=[['human', 'mouse']],
            sparse_output=False,
            handle_unknown='ignore'
        )
        self._species_encoder.fit(df[['species']].values)
        
        # Calculate total features
        self._n_features = 1 + len(aa_categories) * 2 + 2
        self._fitted = True
        return self
    
    def transform(self, df: pd.DataFrame, wildtype_sequences: Optional[dict] = None) -> np.ndarray:
        """Transform data to one-hot encoding."""
        if not self._fitted:
            raise RuntimeError("Encoder not fitted. Call fit() first.")
        
        n_samples = len(df)
        features = []
        
        # Position
        pos = df[['mutation_position']].values
        if self.scale and self._position_scaler is not None:
            pos = self._position_scaler.transform(pos)
        features.append(pos)
        
        # AAs
        wt_aa = df['wildtype_aa'].fillna('-').values.reshape(-1, 1)
        var_aa = df['variant_aa'].fillna('-').values.reshape(-1, 1)
        aa_data = np.hstack([wt_aa, var_aa])
        aa_encoded = self._aa_encoder.transform(aa_data)
        features.append(aa_encoded)
        
        # Species
        species_encoded = self._species_encoder.transform(df[['species']].values)
        features.append(species_encoded)
        
        return np.hstack(features).astype(np.float32)
    
    @property
    def n_features(self) -> int:
        if self._n_features is None:
            raise RuntimeError("Encoder not fitted")
        return self._n_features


# =============================================================================
# FULL SEQUENCE ENCODER
# =============================================================================

class FullSequenceEncoder(BaseEncoder):
    """
    Full sequence encoding: complete mutant sequence as integers.
    
    The mutation is applied to the wildtype sequence and the entire
    sequence is encoded as integers (1-20 for amino acids, 0 for padding).
    
    Output: ~640-700 features (depending on sequence length)
    """
    
    def __init__(
        self, 
        scale: bool = False,  # Usually don't scale sequence data
        scaler_type: str = 'robust',
        max_length: Optional[int] = None,
        pad_value: int = 0
    ):
        super().__init__(scale, scaler_type)
        self.max_length = max_length
        self.pad_value = pad_value
        self._fitted_max_length = None
    
    def fit(self, df: pd.DataFrame, wildtype_sequences: dict) -> 'FullSequenceEncoder':
        """Fit the encoder (determines max sequence length)."""
        if wildtype_sequences is None:
            raise ValueError("wildtype_sequences required for FullSequenceEncoder")
        
        # Determine max length from wildtype sequences
        max_len = 0
        for species_seqs in wildtype_sequences.values():
            for seq in species_seqs.values():
                max_len = max(max_len, len(seq))
        
        self._fitted_max_length = self.max_length or max_len
        
        if self.scale:
            # Generate all sequences to fit scaler
            X = self._encode_all(df, wildtype_sequences)
            self._scaler = self._get_scaler()
            self._scaler.fit(X)
        
        self._fitted = True
        return self
    
    def transform(self, df: pd.DataFrame, wildtype_sequences: dict) -> np.ndarray:
        """Transform data to full sequence encoding."""
        if not self._fitted:
            raise RuntimeError("Encoder not fitted. Call fit() first.")
        if wildtype_sequences is None:
            raise ValueError("wildtype_sequences required for FullSequenceEncoder")
        
        X = self._encode_all(df, wildtype_sequences)
        
        if self.scale and self._scaler is not None:
            X = self._scaler.transform(X)
        
        return X
    
    def _encode_all(self, df: pd.DataFrame, wildtype_sequences: dict) -> np.ndarray:
        """Encode all samples."""
        encoded = []
        
        for _, row in df.iterrows():
            seq = self._apply_mutation(row, wildtype_sequences)
            enc = self._encode_sequence(seq)
            encoded.append(enc)
        
        return np.array(encoded, dtype=np.float32)
    
    def _apply_mutation(self, row: pd.Series, wildtype_sequences: dict) -> str:
        """Apply mutation to wildtype sequence."""
        species = row['species']
        subunit = row.get('protein_subunit', 'alpha')
        
        if species not in wildtype_sequences:
            raise ValueError(f"Unknown species: {species}")
        if subunit not in wildtype_sequences[species]:
            raise ValueError(f"Unknown subunit: {subunit} for species {species}")
        
        sequence = wildtype_sequences[species][subunit]
        position = int(row['mutation_position'])
        
        # Get modification type if available
        mod_type = row.get('modification_type', 'substitution')
        variant_aa = row.get('variant_aa', '')
        
        if pd.isna(variant_aa):
            variant_aa = ''
        
        # Apply mutation
        if mod_type == 'substitution' and variant_aa:
            # Replace amino acid at position (1-based indexing)
            sequence = sequence[:position-1] + variant_aa + sequence[position:]
        elif mod_type == 'deletion':
            # Delete amino acid at position
            sequence = sequence[:position-1] + sequence[position:]
        elif mod_type == 'insertion' and variant_aa:
            # Insert amino acid after position
            sequence = sequence[:position] + variant_aa + sequence[position:]
        elif mod_type == 'stop':
            # Truncate at position
            sequence = sequence[:position-1]
        
        return sequence
    
    def _encode_sequence(self, sequence: str) -> np.ndarray:
        """Encode a single sequence to integers with padding."""
        encoded = [AA_TO_INT.get(aa, 0) for aa in sequence]
        
        # Pad or truncate
        if len(encoded) < self._fitted_max_length:
            encoded.extend([self.pad_value] * (self._fitted_max_length - len(encoded)))
        elif len(encoded) > self._fitted_max_length:
            encoded = encoded[:self._fitted_max_length]
        
        return np.array(encoded, dtype=np.float32)
    
    @property
    def n_features(self) -> int:
        if self._fitted_max_length is None:
            raise RuntimeError("Encoder not fitted")
        return self._fitted_max_length


# =============================================================================
# ENCODER FACTORY
# =============================================================================

def get_encoder(
    encoding: str,
    scale: bool = True,
    scaler_type: str = 'robust',
    **kwargs
) -> BaseEncoder:
    """
    Get encoder instance by name.
    
    Parameters
    ----------
    encoding : str
        Encoding type: 'ordinal', 'onehot', 'fullseq'
    scale : bool
        Whether to scale features
    scaler_type : str
        Scaler type: 'standard' or 'robust'
    **kwargs
        Additional encoder-specific arguments
    
    Returns
    -------
    BaseEncoder
        Encoder instance
    """
    encoders = {
        'ordinal': OrdinalEncoder,
        'onehot': OneHotEncoder,
        'fullseq': FullSequenceEncoder,
        'full_sequence': FullSequenceEncoder,
        'fullsequence': FullSequenceEncoder,
    }
    
    encoding_lower = encoding.lower().replace('-', '').replace('_', '')
    
    # Handle special encoders that have different import paths and don't support scale
    if encoding_lower in ['engineered']:
        from vep.features.engineered import EngineeredFeatureEncoder
        return EngineeredFeatureEncoder(**kwargs)
    elif encoding_lower in ['noahoriginal', 'noah']:
        from vep.features.noah_original import NoahOriginalFeatureEncoder
        return NoahOriginalFeatureEncoder(**kwargs)
    elif encoding_lower in ['combined']:
        from vep.features.noah_original import CombinedFeatureEncoder
        return CombinedFeatureEncoder(**kwargs)
    
    if encoding_lower not in encoders:
        raise ValueError(
            f"Unknown encoding: {encoding}. "
            f"Available: {list(encoders.keys()) + ['engineered', 'noah_original', 'combined']}"
        )
    
    return encoders[encoding_lower](scale=scale, scaler_type=scaler_type, **kwargs)


def get_sklearn_preprocessor(
    encoding: str,
    numeric_cols: list[str] = None,
    categorical_cols: list[str] = None,
) -> ColumnTransformer:
    """
    Get sklearn ColumnTransformer for preprocessing.
    
    This is useful for creating sklearn Pipelines.
    
    Parameters
    ----------
    encoding : str
        Encoding type: 'ordinal', 'onehot'
    numeric_cols : list[str]
        Columns to scale numerically
    categorical_cols : list[str]
        Columns to encode categorically
    
    Returns
    -------
    ColumnTransformer
        Sklearn preprocessor
    """
    if encoding == 'ordinal':
        # Ordinal encoding with scaling
        return ColumnTransformer(
            transformers=[
                ('aa_ordinal', Pipeline([
                    ('ordinal', SklearnOrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
                    ('scaler', RobustScaler())
                ]), ['wildtype_aa', 'variant_aa']),
                ('position_scaler', RobustScaler(), ['mutation_position']),
                ('species_onehot', SklearnOneHotEncoder(
                    sparse_output=False, drop='first', handle_unknown='ignore'
                ), ['species'])
            ],
            remainder='drop'
        )
    
    elif encoding == 'onehot':
        return ColumnTransformer(
            transformers=[
                ('scaler', RobustScaler(), ['mutation_position']),
                ('onehot', SklearnOneHotEncoder(
                    sparse_output=False, drop='first', handle_unknown='ignore'
                ), ['wildtype_aa', 'variant_aa', 'species']),
            ],
            remainder='drop'
        )
    
    else:
        raise ValueError(f"No sklearn preprocessor for encoding: {encoding}")
