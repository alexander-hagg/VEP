"""
Configuration constants for Noah's feature extraction.

These were originally in configs/globals.py in Noah's thesis code.
PDB_ID is imported from the top-level vep/config.py — single source of truth.
"""

from pathlib import Path

# PDB structure — single source of truth in vep/config.py
from vep.config import PDB_ID

# Project paths
NOAH_FEATURES_DIR = Path(__file__).parent
VEP_ROOT = NOAH_FEATURES_DIR.parent.parent.parent
DATA_DIR = VEP_ROOT / "data"

# Structure files
STRUCTURE_DIR = DATA_DIR / "raw" / "structure_files"
WILDTYPE_FASTA_DIR = DATA_DIR / "raw" / "wildtype_fastas"
WILDTYPE_MSA_FILE = DATA_DIR / "processed" / "wildtype_msa.fasta"

# UniProt IDs for ENaC subunits
UNIPROT_IDS = {
    "human_alpha": "P37088",
    "human_beta": "P51168",
    "human_gamma": "P51170",
    "mouse_alpha": "Q61180",
    "mouse_beta": "Q9WU38",
    "mouse_gamma": "Q9WU39",
}

# Default fill values for imputation
# Source: Noah Plingen thesis code, configs/globals.py — only rsa and cbeta_density
# are imputed; b_factor uses structural fallback (neighbor average then chain median).
FILL_VALUES = {
    "rsa": 1.0,  # 1.0 (100% RSA) means fully solvent-exposed (typical for loops/disordered)
    "cbeta_density": 0,  # 0 (no C-beta density) since loops have less density
}

# Theoretical maximum ASA scale (Tien et al., 2013)
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Subunit to PDB chain mapping
SUBUNIT_TO_CHAIN = {"alpha": "A", "beta": "B", "gamma": "C"}

# Feature order for consistent output
# 31 total features: 1 (BLOSUM62) + 10 (wt props) + 10 (mut props) + 10 (deltas)
# + 2 (aligned positions) + 4 (structural) + 1 (unmappable) - some overlap = 31
FEATURE_ORDER = [
    # BLOSUM62 substitution score (1)
    "blosum62_score",
    # Wildtype AA properties (10)
    "wt_hydrophobicity",
    "wt_net_charge",
    "wt_molecular_weight",
    "wt_polarity",
    "wt_bulkiness",
    "wt_flexibility",
    "wt_alpha_helix_propensity",
    "wt_beta_sheet_propensity",
    "wt_volume",
    "wt_isoelectric_point",
    # Mutant AA properties (10)
    "mut_hydrophobicity",
    "mut_net_charge",
    "mut_molecular_weight",
    "mut_polarity",
    "mut_bulkiness",
    "mut_flexibility",
    "mut_alpha_helix_propensity",
    "mut_beta_sheet_propensity",
    "mut_volume",
    "mut_isoelectric_point",
    # Property changes (10 deltas)
    "delta_hydrophobicity",
    "delta_net_charge",
    "delta_molecular_weight",
    "delta_polarity",
    "delta_bulkiness",
    "delta_flexibility",
    "delta_alpha_helix_propensity",
    "delta_beta_sheet_propensity",
    "delta_volume",
    "delta_isoelectric_point",
    # MSA aligned positions (2)
    "aligned_position_human",
    "aligned_position_mouse",
    # Structural features (5)
    "rsa",
    "cbeta_density",
    "b_factor",
    "ss_dssp",
    "is_unmappable",
]
