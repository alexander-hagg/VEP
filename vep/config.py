"""
Global configuration for VEP experiments.

This module provides centralized configuration management for:
- Random seeds for reproducibility
- File paths and directories
- Model hyperparameter spaces
- Feature group definitions
- Experiment settings
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import yaml


# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Project root directory (where pyproject.toml lives)
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Provenance files: inputs to the dataset-composition numbers reported in the
# paper's Methods (raw entry count, cleaning counts, conflict count). They are
# NOT used to train any model -- the analysis dataset is the curated CSV in
# DATA_DIR. See data/provenance/README.md.
PROVENANCE_DIR = DATA_DIR / "provenance"

# Results directories
RESULTS_DIR = PROJECT_ROOT / "results"

# Structure files
STRUCTURE_DIR = RAW_DATA_DIR / "structure_files"
WILDTYPE_FASTA_DIR = RAW_DATA_DIR / "wildtype_fastas"

# Create directories if they don't exist
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR, 
                 RESULTS_DIR, STRUCTURE_DIR, WILDTYPE_FASTA_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# =============================================================================
# RANDOM SEEDS
# =============================================================================

# Default seeds for multi-seed evaluation (5 seeds for standard experiments)
DEFAULT_SEEDS = [42, 123, 456, 789, 1011]

# Extended seeds for species transfer experiments (10 seeds for robustness)
# Needed due to smaller human sample sizes (~74 samples)
SPECIES_TRANSFER_SEEDS = [42, 123, 456, 789, 1011, 2024, 3142, 4269, 5555, 6789]

# Primary seed for single-seed experiments
PRIMARY_SEED = 42


# =============================================================================
# BIOLOGICAL CONSTANTS
# =============================================================================

# PDB structure for ENaC
# Can be overridden at runtime via the PDB_ID environment variable:
#   PDB_ID=6BQN python ...
#   sbatch --export=PDB_ID=6BQN script.sh
# options: 6BQN, 6WTH, 6WTH_6BQN (combined)
import os as _os
PDB_ID: str = _os.environ.get("PDB_ID", "6WTH_6BQN")

# Pseudo-resolution of terminal IDR gap variants.
# When True, positions outside the PDB ATOM range (N- and C-terminal disordered
# tails) receive: ss_dssp="-" (coil/7), b_factor=chain_max, is_unmappable=0.
# Set to False to reproduce pre-v1 behaviour (all unmapped positions treated
# identically, ss_dssp=0/α-helix, is_unmappable=1).
# Can also be overridden via the PSEUDO_RESOLUTION environment variable:
#   PSEUDO_RESOLUTION=0 python ...
PSEUDO_RESOLUTION: bool = _os.environ.get("PSEUDO_RESOLUTION", "1") != "0"
PSEUDO_RESOLUTION_VERSION: str = "v1"

del _os

# UniProt IDs for ENaC subunits
UNIPROT_IDS = {
    "human_alpha": "P37088",
    "human_beta": "P51168",
    "human_gamma": "P51170",
    "mouse_alpha": "Q61180",
    "mouse_beta": "Q9WU38",
    "mouse_gamma": "Q9WU39",
}

# Label mapping
LABEL_MAPPING = {
    "loss-of-function": -1,
    "no-net-effect": 0,
    "gain-of-function": 1,
}

LABEL_NAMES = {v: k for k, v in LABEL_MAPPING.items()}

# Amino acid alphabet
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {aa: i for i, aa in enumerate(AMINO_ACIDS, start=1)}
INT_TO_AA = {i: aa for aa, i in AA_TO_INT.items()}


# =============================================================================
# FEATURE GROUPS (from Noah's thesis)
# =============================================================================

# Feature groups for ablation studies.
# These are the *combined* encoding groups (eng_ + noah_ prefixed).
# Feature groups per encoder are defined in vep/features/.
FEATURE_GROUPS = {
    'physicochemical': {
        'desc': 'AA physicochemical properties (wt/variant/delta) + propensities',
        'engineered': 24,   # 8 AAIndex props × {wt, mt, diff}
        'noah': 15,          # 5 props × {wt, variant, Δ}
        'combined': 33,      # 24 eng kept − 15 dup + 15 noah + 9 propensities
    },
    'structural': {
        'desc': '3-D structural features (RSA, DSSP, B-factor, etc.)',
        'engineered': 5,     # rsa, bfactor, dssp_helix/sheet/coil
        'noah': 14,          # rsa, cbeta, b_factor, ss_dssp, unmappable + 3 propensities×3
        'combined': 8,       # 3 eng DSSP kept + 5 noah (rsa, cbeta, bfactor, ss_dssp, unmappable)
    },
    'sequential_evolutionary': {
        'desc': 'Sequence context, conservation, metadata',
        'engineered': 8,     # blosum×2, position, subunit×3, species×2
        'noah': 2,           # blosum62_score, aligned_position
        'combined': 9,       # 7 eng kept − 1 blosum dup + 2 noah + 1 aligned_position
    },
}

# Fill values for missing structural features
STRUCTURAL_FILL_VALUES = {
    "rsa": 1.0,  # Fully solvent-exposed
    "cbeta_density": 0,  # No C-beta density
}


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Models available in both approaches
CORE_MODELS = ['logistic_regression', 'svm_rbf', 'random_forest', 'lightgbm']

# Additional models
EXTENDED_MODELS = ['svm_linear', 'knn', 'gaussian_nb', 'mlp', 'xgboost', 'catboost']

# All models
ALL_MODELS = CORE_MODELS + EXTENDED_MODELS

# Model display names
MODEL_DISPLAY_NAMES = {
    'logistic_regression': 'Logistic Regression',
    'svm_rbf': 'SVM (RBF)',
    'svm_linear': 'SVM (Linear)',
    'random_forest': 'Random Forest',
    'lightgbm': 'LightGBM',
    'knn': 'KNN',
    'gaussian_nb': 'Gaussian Naïve Bayes',
    'mlp': 'Multilayer Perceptron',
    'xgboost': 'XGBoost',
    'catboost': 'CatBoost',
}


# =============================================================================
# ENCODING CONFIGURATION
# =============================================================================

# Encoding strategies
ENCODING_STRATEGIES = {
    'ordinal': 'Ordinal encoding (position + integer-encoded AAs)',
    'onehot': 'One-hot encoding (position + one-hot AAs + species)',
    'fullseq': 'Full sequence encoding (complete mutant sequence)',
    'engineered': 'Engineered features (8 AAIndex properties, 37 features)',
    'engineered_original': 'Original thesis features (5 AA properties, 31 features)',
    'combined': 'Deduplicated concatenation of engineered + engineered_original (50 features)',
}


# =============================================================================
# CROSS-VALIDATION CONFIGURATION
# =============================================================================

@dataclass
class CVConfig:
    """Configuration for cross-validation."""
    n_outer_folds: int = 5
    n_inner_folds: int = 5
    seeds: list[int] = field(default_factory=lambda: DEFAULT_SEEDS.copy())
    stratified: bool = True
    shuffle: bool = True
    
    @property
    def n_seeds(self) -> int:
        return len(self.seeds)


@dataclass
class HyperoptConfig:
    """Configuration for hyperparameter optimization."""
    n_trials: int = 50
    timeout: Optional[int] = None  # seconds
    sampler: str = 'tpe'  # 'tpe', 'random', 'cmaes'
    pruner: str = 'median'  # 'median', 'hyperband', 'none'
    n_jobs: int = 1


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

@dataclass
class Config:
    """Main configuration class for VEP experiments."""
    
    # Experiment identification
    experiment_name: str = "default"
    approach: str = "both"  # 'domain_driven', 'data_driven', 'both'
    
    # Data configuration
    species: list[str] = field(default_factory=lambda: ['human', 'mouse'])
    subunits: list[str] = field(default_factory=lambda: ['alpha'])
    
    # Model configuration
    models: list[str] = field(default_factory=lambda: CORE_MODELS.copy())
    encodings: list[str] = field(default_factory=lambda: ['ordinal', 'onehot', 'fullseq'])
    
    # CV configuration
    cv: CVConfig = field(default_factory=CVConfig)
    
    # Hyperparameter optimization
    hyperopt: HyperoptConfig = field(default_factory=HyperoptConfig)
    
    # Execution environment
    use_hpc: bool = False
    n_jobs: int = -1  # -1 for all cores
    verbose: int = 1
    
    # Output configuration
    results_dir: Path = field(default_factory=lambda: RESULTS_DIR)
    save_predictions: bool = True
    save_models: bool = False
    compute_feature_importance: bool = False
    
    @classmethod
    def from_yaml(cls, path: str | Path) -> 'Config':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Handle nested configs
        if 'cv' in data:
            data['cv'] = CVConfig(**data['cv'])
        if 'hyperopt' in data:
            data['hyperopt'] = HyperoptConfig(**data['hyperopt'])
        if 'results_dir' in data:
            data['results_dir'] = Path(data['results_dir'])
            
        return cls(**data)
    
    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        data = self._to_dict()
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    def _to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            'experiment_name': self.experiment_name,
            'approach': self.approach,
            'species': self.species,
            'subunits': self.subunits,
            'models': self.models,
            'encodings': self.encodings,
            'cv': {
                'n_outer_folds': self.cv.n_outer_folds,
                'n_inner_folds': self.cv.n_inner_folds,
                'seeds': self.cv.seeds,
                'stratified': self.cv.stratified,
                'shuffle': self.cv.shuffle,
            },
            'hyperopt': {
                'n_trials': self.hyperopt.n_trials,
                'timeout': self.hyperopt.timeout,
                'sampler': self.hyperopt.sampler,
                'pruner': self.hyperopt.pruner,
                'n_jobs': self.hyperopt.n_jobs,
            },
            'use_hpc': self.use_hpc,
            'n_jobs': self.n_jobs,
            'verbose': self.verbose,
            'results_dir': str(self.results_dir),
            'save_predictions': self.save_predictions,
            'save_models': self.save_models,
            'compute_feature_importance': self.compute_feature_importance,
        }


# =============================================================================
# GLOBAL CONFIG INSTANCE
# =============================================================================

_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config


def load_config(path: str | Path) -> Config:
    """Load and set global configuration from YAML file."""
    config = Config.from_yaml(path)
    set_config(config)
    return config
