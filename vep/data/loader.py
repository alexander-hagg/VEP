"""
Unified data loading for VEP experiments.

This module provides functions to load mutation data and wildtype sequences
in a standardized format, supporting both Noah's thesis data format and
the original mutation data.
"""

import json
import warnings
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd

from vep.config import (
    RAW_DATA_DIR, 
    PROCESSED_DATA_DIR,
    DATA_DIR,
    LABEL_MAPPING,
    PROJECT_ROOT,
)


# =============================================================================
# DATA FILE PATHS
# =============================================================================

# Raw data files (original format)
ORIGINAL_MUTATION_FILE = RAW_DATA_DIR / "mutant_data.csv"
ORIGINAL_WILDTYPE_FILE = RAW_DATA_DIR / "wildtype_sequences.json"

# Alternative locations (backward compatibility)
ALT_MUTATION_FILE = PROJECT_ROOT / "data" / "mutant_data.csv"
ALT_WILDTYPE_FILE = PROJECT_ROOT / "data" / "wildtype_sequences.json"

# Curated dataset (revised 2026-06-08, all samples unfiltered)
CURATED_MUTATION_FILE = DATA_DIR / "2026-07-14_VEP_Revised_Data_KL.csv"

# Noah's cleaned data (moved from archive to data/processed)
NOAH_CLEANED_FILE = PROCESSED_DATA_DIR / "noah_cleaned.csv"

# Processed/cached data
CLEANED_MUTATION_FILE = PROCESSED_DATA_DIR / "cleaned_mutations.csv"
CLEANED_NODUP_MUTATION_FILE = PROCESSED_DATA_DIR / "cleaned_mutations_nodup.csv"
CLEANED_NOCONFLICT_FILE = PROCESSED_DATA_DIR / "cleaned_mutations_noconflict.csv"


# =============================================================================
# COLUMN MAPPINGS
# =============================================================================

# Mapping from original column names to standardized names.
# The `curated` source supplies two additional columns.
ORIGINAL_TO_STANDARD = {
    'OID': 'oid',
    'Species': 'species',
    'ENaC subunit': 'protein_subunit',
    'Modification type': 'modification_type',
    'AA position': 'mutation_position',
    'Initial AA': 'wildtype_aa',
    'New AA': 'variant_aa',
    'Effect': 'effect',
    'Measuring Technique': 'measuring_technique',
    'Pathology': 'pathology',
    'Reference (PMID)': 'pmid',
    'Entry by': 'entry_by',
    'Correct?': 'is_correct',
    # Curated-source-only columns
    'Used in paper': 'used_in_paper',
    'Use (based on revision 14.07.2026)': 'use_flag',
    'Use (based on revision 08.06.2026)': 'use_flag',
}

# Standardized column names
REQUIRED_COLUMNS = [
    'species', 'protein_subunit', 'mutation_position', 
    'wildtype_aa', 'variant_aa', 'effect'
]


# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================

def load_mutation_data(
    source: Literal['original', 'cleaned', 'cleaned_nodup', 'cleaned_noconflict', 'noah', 'curated'] = 'cleaned_nodup',
    species: Optional[list[str]] = None,
    subunits: Optional[list[str]] = None,
    effects: Optional[list[str]] = None,
    include_modification_types: Optional[list[str]] = None,
    exclude_modification_types: Optional[list[str]] = None,
    use_flag_filter: bool = False,
) -> pd.DataFrame:
    """
    Load mutation data from various sources with optional filtering.
    
    Parameters
    ----------
    source : str
        Data source to load:
        - 'original': Raw mutation data (data/mutant_data.csv)
        - 'cleaned': Processed and cleaned data (keeps conflicting annotations)
        - 'cleaned_nodup': Cleaned data with all exact duplicates removed (keeps first)
        - 'cleaned_noconflict': cleaned_nodup minus all mutation identities with
          conflicting effect labels (36 identities, conflict-free label set)
        - 'noah': Noah's pre-cleaned dataset
    species : list[str], optional
        Filter by species (e.g., ['human', 'mouse'])
    subunits : list[str], optional
        Filter by protein subunit (e.g., ['alpha', 'beta', 'gamma'])
    effects : list[str], optional
        Filter by effect type (e.g., ['gain-of-function', 'loss-of-function'])
    include_modification_types : list[str], optional
        Only include these modification types (e.g., ['substitution'])
    exclude_modification_types : list[str], optional
        Exclude these modification types (e.g., ['frameshift'])
    
    Returns
    -------
    pd.DataFrame
        Mutation data with standardized column names
    
    Examples
    --------
    >>> df = load_mutation_data(source='curated')
    >>> df = load_mutation_data(source='cleaned_nodup', subunits=['alpha'])
    >>> df = load_mutation_data(species=['human'], effects=['gain-of-function'])
    """
    # Select file based on source
    if source == 'curated':
        # Curated source: load all samples unfiltered, no row dropping
        if not CURATED_MUTATION_FILE.exists():
            raise FileNotFoundError(
                f"Curated dataset not found at {CURATED_MUTATION_FILE}. "
                "Ensure '2026-07-14_VEP_Revised_Data_KL.csv' exists in the data/ directory."
            )
        df = _load_curated_format(CURATED_MUTATION_FILE)
        # Skip clean_mutation_data() — the curated file is the ground truth
        # Apply only species/subunit/effect filters if requested
        if species is not None:
            species_lower = [s.lower() for s in species]
            df = df[df['species'].str.lower().isin(species_lower)]
        if subunits is not None:
            subunits_lower = [s.lower() for s in subunits]
            df = df[df['protein_subunit'].str.lower().isin(subunits_lower)]
        if effects is not None:
            df = df[df['effect'].isin(effects)]
        # Apply use_flag filter if requested
        if use_flag_filter and 'use_flag' in df.columns:
            before = len(df)
            df = df[df['use_flag'].astype(str).str.upper() == 'Y'].copy()
            if len(df) < before:
                import warnings
                warnings.warn(
                    f"Filtered {before - len(df)} rows where use_flag != 'Y'. "
                    f"Remaining: {len(df)} rows."
                )
        return df.reset_index(drop=True)
    elif source == 'original':
        file_path = _find_file(ORIGINAL_MUTATION_FILE, ALT_MUTATION_FILE)
        df = _load_original_format(file_path)
    elif source == 'cleaned_nodup':
        if CLEANED_NODUP_MUTATION_FILE.exists():
            df = pd.read_csv(CLEANED_NODUP_MUTATION_FILE, sep=';')
        else:
            # Fall back to cleaning on the fly
            df = load_mutation_data(source='original')
            df = clean_mutation_data(df, remove_duplicate_mutations=True)
    elif source == 'cleaned_noconflict':
        if not CLEANED_NOCONFLICT_FILE.exists():
            raise FileNotFoundError(
                f"Conflict-free dataset not found at {CLEANED_NOCONFLICT_FILE}. "
                "Run scripts/data/analyze_duplicates.py to generate it."
            )
        df = pd.read_csv(CLEANED_NOCONFLICT_FILE, sep=';')
    elif source == 'cleaned':
        # Alias for cleaned_nodup (backward compatibility)
        return load_mutation_data(
            source='cleaned_nodup',
            species=species,
            subunits=subunits,
            effects=effects,
            include_modification_types=include_modification_types,
            exclude_modification_types=exclude_modification_types,
        )
    elif source == 'noah':
        if not NOAH_CLEANED_FILE.exists():
            raise FileNotFoundError(
                f"Noah's cleaned data not found at {NOAH_CLEANED_FILE}. "
                "Please ensure data/processed/noah_cleaned.csv exists."
            )
        df = pd.read_csv(NOAH_CLEANED_FILE, sep=';')
        # Noah's data has numeric effect labels (0, 1, 2), convert to string
        if df['effect'].dtype in ['int64', 'int32']:
            reverse_label_map = {0: 'loss-of-function', 1: 'no-net-effect', 2: 'gain-of-function'}
            df['effect'] = df['effect'].map(reverse_label_map)
    else:
        raise ValueError(f"Unknown source: {source}. Use 'original', 'cleaned', 'cleaned_nodup', 'cleaned_noconflict', 'noah', or 'curated'.")
    
    # Apply filters
    if species is not None:
        species_lower = [s.lower() for s in species]
        df = df[df['species'].str.lower().isin(species_lower)]
    
    if subunits is not None:
        subunits_lower = [s.lower() for s in subunits]
        df = df[df['protein_subunit'].str.lower().isin(subunits_lower)]
    
    if effects is not None:
        df = df[df['effect'].isin(effects)]
    
    if include_modification_types is not None and 'modification_type' in df.columns:
        df = df[df['modification_type'].isin(include_modification_types)]
    
    if exclude_modification_types is not None and 'modification_type' in df.columns:
        df = df[~df['modification_type'].isin(exclude_modification_types)]
    
    return df.reset_index(drop=True)


def _find_file(*paths: Path) -> Path:
    """Find first existing file from list of paths."""
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(f"No file found. Searched: {[str(p) for p in paths]}")


def _load_original_format(file_path: Path) -> pd.DataFrame:
    """Load and standardize original mutation data format."""
    df = pd.read_csv(file_path, sep=';')
    
    # Rename columns to standard names
    df = df.rename(columns=ORIGINAL_TO_STANDARD)
    
    # Lowercase species and subunit
    if 'species' in df.columns:
        df['species'] = df['species'].str.lower()
    if 'protein_subunit' in df.columns:
        df['protein_subunit'] = df['protein_subunit'].str.lower()
    
    # Standardize effect labels
    if 'effect' in df.columns:
        df['effect'] = df['effect'].str.lower().str.strip()
    
    return df


def _load_curated_format(file_path: Path) -> pd.DataFrame:
    """Load and standardize the curated (revised 2026) mutation dataset.
    
    No rows are dropped. All samples from the CSV are returned with
    standardised column names. This is the ground-truth curated dataset
    and should not undergo any heuristic filtering.
    
    NaN values in AA columns (deletion rows) are filled with empty string
    to prevent downstream encoders from crashing on them.
    """
    df = pd.read_csv(file_path, sep=',')
    
    # Rename columns to standard names
    rename_map = {k: v for k, v in ORIGINAL_TO_STANDARD.items() if k in df.columns}
    df = df.rename(columns=rename_map)
    
    # Fill NaN in AA columns with empty string (deletion/frameshift rows)
    for col in ['wildtype_aa', 'variant_aa']:
        if col in df.columns:
            df[col] = df[col].fillna('')
    
    # Standardize text columns
    if 'species' in df.columns:
        df['species'] = df['species'].str.lower()
    if 'protein_subunit' in df.columns:
        df['protein_subunit'] = df['protein_subunit'].str.lower()
    if 'effect' in df.columns:
        df['effect'] = df['effect'].str.lower().str.strip()
    if 'modification_type' in df.columns:
        df['modification_type'] = df['modification_type'].str.lower().str.strip()
    
    return df


def clean_mutation_data(
    df: pd.DataFrame, 
    remove_duplicate_mutations: bool = False
) -> pd.DataFrame:
    """
    Clean and validate mutation data.
    
    Operations:
    - Drop rows with missing required columns
    - Filter to single-position substitutions only
    - Standardize column values
    - Remove duplicates (behavior controlled by remove_duplicate_mutations)
    - Validate amino acid codes
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw mutation data
    remove_duplicate_mutations : bool, default=False
        If False: Remove only exact duplicates (same mutation + effect), keep conflicting annotations
        If True: Remove all duplicate mutations (same mutation), keeping only first occurrence
    
    Returns
    -------
    pd.DataFrame
        Cleaned mutation data
    """
    df = df.copy()
    
    # Ensure required columns exist
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Drop rows with missing essential values
    essential = ['species', 'protein_subunit', 'mutation_position', 'wildtype_aa', 'effect']
    initial_len = len(df)
    df = df.dropna(subset=essential)
    if len(df) < initial_len:
        warnings.warn(f"Dropped {initial_len - len(df)} rows with missing essential values")
    
    # Filter to valid single-position mutations (not ranges like '526 - 548')
    def is_valid_position(pos):
        """Check if position is a valid single integer."""
        try:
            int(str(pos).strip())
            return True
        except ValueError:
            return False
    
    before_pos = len(df)
    df = df[df['mutation_position'].apply(is_valid_position)]
    if len(df) < before_pos:
        warnings.warn(f"Dropped {before_pos - len(df)} rows with non-numeric positions")
    
    # Convert mutation_position to integer
    df['mutation_position'] = df['mutation_position'].astype(int)
    
    # Filter to substitutions only (single AA changes, not deletions/insertions/frameshifts)
    if 'modification_type' in df.columns:
        before_mod = len(df)
        df = df[df['modification_type'].isin(['substitution', 'Substitution'])]
        if len(df) < before_mod:
            warnings.warn(f"Filtered to substitutions only: {before_mod - len(df)} rows removed")
    
    # Standardize amino acid codes (uppercase, single letter)
    for col in ['wildtype_aa', 'variant_aa']:
        if col in df.columns:
            df[col] = df[col].str.upper().str.strip()
    
    # Filter to valid single-letter amino acids
    valid_aa = set('ACDEFGHIKLMNPQRSTVWY')
    
    def is_valid_aa(aa):
        """Check if amino acid is valid single letter."""
        if pd.isna(aa):
            return False
        aa = str(aa).strip().upper()
        return len(aa) == 1 and aa in valid_aa
    
    before_aa = len(df)
    df = df[df['wildtype_aa'].apply(is_valid_aa) & df['variant_aa'].apply(is_valid_aa)]
    if len(df) < before_aa:
        warnings.warn(f"Dropped {before_aa - len(df)} rows with invalid amino acids")
    
    # Remove duplicates based on strategy
    before_dup = len(df)
    
    if remove_duplicate_mutations:
        # Remove ALL duplicate mutations (same mutation identity, regardless of effect)
        # This creates a cleaner dataset but loses information about conflicting annotations
        df = df.drop_duplicates(
            subset=['species', 'protein_subunit', 'mutation_position', 'wildtype_aa', 'variant_aa'],
            keep='first'
        )
        if len(df) < before_dup:
            warnings.warn(f"Dropped {before_dup - len(df)} duplicate mutation rows (removed conflicting annotations)")
    else:
        # Remove only exact duplicates (same mutation + same effect)
        # Keep conflicting annotations (same mutation, different effects) as they represent
        # disagreements in the literature that may be informative for model uncertainty
        df = df.drop_duplicates(
            subset=['species', 'protein_subunit', 'mutation_position', 'wildtype_aa', 'variant_aa', 'effect'],
            keep='first'
        )
        if len(df) < before_dup:
            warnings.warn(f"Dropped {before_dup - len(df)} exact duplicate rows")
    
    return df.reset_index(drop=True)


def load_wildtype_sequences(
    source: Literal['json', 'fasta'] = 'json'
) -> dict[str, dict[str, str]]:
    """
    Load wildtype ENaC sequences.
    
    Parameters
    ----------
    source : str
        Source format: 'json' or 'fasta'
    
    Returns
    -------
    dict[str, dict[str, str]]
        Nested dictionary: {species: {subunit: sequence}}
    
    Examples
    --------
    >>> seqs = load_wildtype_sequences()
    >>> human_alpha = seqs['human']['alpha']
    """
    if source == 'json':
        file_path = _find_file(ORIGINAL_WILDTYPE_FILE, ALT_WILDTYPE_FILE)
        with open(file_path, 'r') as f:
            return json.load(f)
    elif source == 'fasta':
        # TODO: Implement FASTA loading
        raise NotImplementedError("FASTA loading not yet implemented")
    else:
        raise ValueError(f"Unknown source: {source}")


def get_dataset(
    name: str,
    encoding: str = 'ordinal',
    source: str = 'cleaned',
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Get a ready-to-use dataset with specified encoding.
    
    Predefined dataset configurations:
    - 'cross_species_alpha': Human + Mouse, Alpha subunit only
    - 'mouse_alpha': Mouse only, Alpha subunit
    - 'human_alpha': Human only, Alpha subunit
    - 'mouse_all_subunits': Mouse only, all subunits
    - 'human_all_subunits': Human only, all subunits
    - 'full_dataset': All species, all subunits
    
    Parameters
    ----------
    name : str
        Dataset configuration name
    encoding : str
        Encoding strategy: 'ordinal', 'onehot', 'fullseq', 'engineered'
    source : str
        Data source: 'original', 'cleaned', 'noah'
    
    Returns
    -------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Labels
    metadata : pd.DataFrame
        Original data for reference
    """
    from vep.data.encoders import get_encoder
    
    # Define dataset configurations
    configs = {
        'cross_species_alpha': {'species': ['human', 'mouse'], 'subunits': ['alpha']},
        'mouse_alpha': {'species': ['mouse'], 'subunits': ['alpha']},
        'human_alpha': {'species': ['human'], 'subunits': ['alpha']},
        'mouse_all_subunits': {'species': ['mouse'], 'subunits': ['alpha', 'beta', 'gamma']},
        'human_all_subunits': {'species': ['human'], 'subunits': ['alpha', 'beta', 'gamma']},
        'full_dataset': {'species': ['human', 'mouse'], 'subunits': ['alpha', 'beta', 'gamma']},
    }
    
    if name not in configs:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(configs.keys())}")
    
    config = configs[name]
    
    # Load filtered data
    df = load_mutation_data(
        source=source,
        species=config['species'],
        subunits=config['subunits'],
        exclude_modification_types=['frameshift'],  # Always exclude frameshift
    )
    
    # Encode data
    encoder = get_encoder(encoding)
    
    if encoding == 'engineered':
        # Use engineered feature encoder
        from vep.features import EngineeredFeatureEncoder
        extractor = EngineeredFeatureEncoder()
        X = extractor.fit_transform(df)
    else:
        # Use sequence-based encoding
        wt_sequences = load_wildtype_sequences()
        X = encoder.fit_transform(df, wt_sequences)
    
    # Extract labels
    if 'effect' in df.columns:
        if df['effect'].dtype == 'object':
            y = df['effect'].map(LABEL_MAPPING).values
        else:
            y = df['effect'].values
    else:
        raise ValueError("No 'effect' column found in data")
    
    return X, y, df


def encode_labels(effects: pd.Series) -> np.ndarray:
    """Convert effect strings to numeric labels."""
    if effects.dtype == 'object':
        return effects.map(LABEL_MAPPING).values
    return effects.values


def decode_labels(labels: np.ndarray) -> list[str]:
    """Convert numeric labels back to effect strings."""
    from vep.config import LABEL_NAMES
    return [LABEL_NAMES[int(l)] for l in labels]


# =============================================================================
# GROUP KEYS (for StratifiedGroupKFold CV; v2 zooimprovement plumbing)
# =============================================================================
# Thin wrapper re-exports of `make_position_group_key` and
# `make_full_group_key` from `scripts.zooimprovement.common` so the HPC
# drivers (which do not import from `scripts.zooimprovement/`) can
# call `from vep.data.loader import make_position_group_key` without
# triggering a circular import.  The implementations are kept
# duplicated for that reason; they are short, stable, and only depend
# on ``hashlib`` (stdlib).
import hashlib as _hashlib


def _stable_group_hash(*parts: object) -> str:
    """Stable SHA-1 of a tuple of parts (string-joined)."""
    s = "|".join(str(p) for p in parts)
    return _hashlib.sha1(s.encode("utf-8")).hexdigest()


def make_position_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key = (species, subunit, position) hashed together.

    Returned array is suitable for the ``groups=`` kwarg of
    ``StratifiedGroupKFold``.  The same recipe lives in
    ``scripts/zooimprovement/common.py`` (E1 V1 winning variant).
    """
    keys = (
        df["species"].astype(str) + "|"
        + df["protein_subunit"].astype(str) + "|"
        + df["mutation_position"].astype(str)
    )
    return np.array([_stable_group_hash(k) for k in keys.values])


def make_full_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key = (species, subunit, position, PMID) hashed together."""
    keys = (
        df["species"].astype(str) + "|"
        + df["protein_subunit"].astype(str) + "|"
        + df["mutation_position"].astype(str) + "|"
        + df["pmid"].astype(str)
    )
    return np.array([_stable_group_hash(k) for k in keys.values])
