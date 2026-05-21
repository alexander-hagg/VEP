"""
Structural feature extraction from PDB 6BQN.

This module provides functions to extract structural features from protein
variants mapped to the ENaC cryo-EM structure (PDB 6BQN), including:
- Secondary structure assignments (DSSP, mmCIF)
- Relative solvent accessibility (RSA)
- C-beta density (local packing)
- B-factor (temperature factor/mobility)
"""

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from Bio import PDB
from Bio.PDB import MMCIF2Dict, MMCIFParser
from Bio.PDB.DSSP import make_dssp_dict
from Bio.PDB.Polypeptide import is_aa, protein_letters_3to1
from Bio.PDB.Structure import Structure
from scipy.spatial import cKDTree

from vep.features.noah_features import config as _noah_cfg
from vep.features.noah_features.position_features import load_uniprot_sequences


def _parse_mmcif_secondary_structure(mmcif_dict: dict) -> dict[str, dict[tuple[str, int], str]]:
    """
    Parse secondary structure annotations from mmCIF dictionary.

    Args:
        mmcif_dict: Dictionary from MMCIF2Dict parsing

    Returns:
        Mapping from (chain_id, res_id) to secondary structure code
    """
    ss_dict = {"structure": {}, "sheet_id": {}}

    # Parse helices from _struct_conf
    if "_struct_conf.conf_type_id" in mmcif_dict:
        conf_types = mmcif_dict["_struct_conf.conf_type_id"]
        beg_chains = mmcif_dict["_struct_conf.beg_auth_asym_id"]
        beg_seq_ids = mmcif_dict["_struct_conf.beg_auth_seq_id"]
        end_chains = mmcif_dict["_struct_conf.end_auth_asym_id"]
        end_seq_ids = mmcif_dict["_struct_conf.end_auth_seq_id"]

        if not isinstance(conf_types, list):
            conf_types = [conf_types]
            beg_chains = [beg_chains]
            beg_seq_ids = [beg_seq_ids]
            end_chains = [end_chains]
            end_seq_ids = [end_seq_ids]

        for conf_type, beg_chain, beg_seq, end_chain, end_seq in zip(
            conf_types, beg_chains, beg_seq_ids, end_chains, end_seq_ids
        ):
            if conf_type.startswith("HELX"):
                start_res = int(beg_seq)
                end_res = int(end_seq)
                for res_id in range(start_res, end_res + 1):
                    ss_dict["structure"][(beg_chain, res_id)] = conf_type

    # Parse sheets from _struct_sheet_range
    if "_struct_sheet_range.sheet_id" in mmcif_dict:
        sheet_ids = mmcif_dict["_struct_sheet_range.sheet_id"]
        beg_chains = mmcif_dict["_struct_sheet_range.beg_auth_asym_id"]
        beg_seq_ids = mmcif_dict["_struct_sheet_range.beg_auth_seq_id"]
        end_chains = mmcif_dict["_struct_sheet_range.end_auth_asym_id"]
        end_seq_ids = mmcif_dict["_struct_sheet_range.end_auth_seq_id"]

        if not isinstance(sheet_ids, list):
            sheet_ids = [sheet_ids]
            beg_chains = [beg_chains]
            beg_seq_ids = [beg_seq_ids]
            end_chains = [end_chains]
            end_seq_ids = [end_seq_ids]

        for sheet_id, beg_chain, beg_seq, end_chain, end_seq in zip(
            sheet_ids, beg_chains, beg_seq_ids, end_chains, end_seq_ids
        ):
            start_res = int(beg_seq)
            end_res = int(end_seq)
            for res_id in range(start_res, end_res + 1):
                ss_dict["structure"][(beg_chain, res_id)] = "SHEET"
                ss_dict["sheet_id"][(beg_chain, res_id)] = f"SHEET_{sheet_id}"

    return ss_dict


def build_wildtype_to_structure_maps(
    uniprot_seqs: dict, structure: Structure
) -> dict[str, dict[int, tuple | None]]:
    """
    Create alignment-based mapping from UniProt wildtype positions to PDB residue IDs.

    Args:
        uniprot_seqs: Dictionary of UniProt sequence records
        structure: Bio.PDB.Structure object

    Returns:
        Mapping dictionary: master_maps[species_subunit][position] = pdb_residue_id
    """
    from Bio import Align

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")

    master_maps = {}

    for seq_key, seq_record in uniprot_seqs.items():
        species, subunit = seq_key.split("_", 1)
        chain_id = _noah_cfg.SUBUNIT_TO_CHAIN[subunit]

        try:
            pdb_chain = structure[0][chain_id]
        except KeyError:
            raise ValueError(f"Chain {chain_id} not found in structure")

        # Extract PDB chain sequence
        pdb_residues = []
        pdb_res_ids = []
        for residue in pdb_chain:
            if is_aa(residue):
                three_letter = residue.resname
                if three_letter in protein_letters_3to1:
                    pdb_residues.append(protein_letters_3to1[three_letter])
                    pdb_res_ids.append(residue.id)

        pdb_sequence = "".join(pdb_residues)
        uniprot_sequence = str(seq_record.seq)

        # Perform alignment
        alignments = aligner.align(uniprot_sequence, pdb_sequence)
        best_alignment = alignments[0]

        # Process alignment to create mapping
        alignment_map = {}
        aligned_uniprot = best_alignment.aligned[0]
        aligned_pdb = best_alignment.aligned[1]

        for uniprot_block, pdb_block in zip(aligned_uniprot, aligned_pdb):
            uniprot_start, uniprot_end = uniprot_block
            pdb_start, pdb_end = pdb_block

            if pdb_start == pdb_end:
                for pos in range(uniprot_start, uniprot_end):
                    alignment_map[pos + 1] = None
            else:
                for i, pos in enumerate(range(uniprot_start, uniprot_end)):
                    pdb_idx = pdb_start + i
                    if pdb_idx < len(pdb_res_ids):
                        alignment_map[pos + 1] = pdb_res_ids[pdb_idx]
                    else:
                        alignment_map[pos + 1] = None

        master_maps[seq_key] = alignment_map

    return master_maps


def load_data_resources(structure_dir: Optional[Path] = None) -> dict[str, Any]:
    """
    Load all data files needed for structural feature extraction.

    Args:
        structure_dir: Path to directory containing structure files

    Returns:
        Dictionary containing:
            - 'structure': Bio.PDB.Structure object
            - 'dssp_dict': DSSP dictionary
            - 'mmcif_ss_dict': Secondary structure mapping from mmCIF
            - 'max_asa_scale': Maximum ASA values for RSA calculation
    """
    if structure_dir is None:
        structure_dir = _noah_cfg.STRUCTURE_DIR
    
    structure_dir = Path(structure_dir)
    resources = {}

    # Load PDB structure
    cif_filepath = structure_dir / f"{_noah_cfg.PDB_ID}.cif"
    if not cif_filepath.exists():
        raise FileNotFoundError(f"PDB CIF file not found: {cif_filepath}")

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(_noah_cfg.PDB_ID, str(cif_filepath))
    resources["structure"] = structure

    # Load DSSP data
    dssp_filepath = structure_dir / f"{_noah_cfg.PDB_ID}.dssp"
    if not dssp_filepath.exists():
        raise FileNotFoundError(f"DSSP file not found: {dssp_filepath}")

    try:
        dssp_dict, _ = make_dssp_dict(str(dssp_filepath))
        resources["dssp_dict"] = dssp_dict
    except Exception as e:
        raise RuntimeError(f"Failed to parse DSSP file: {e}")

    # Parse mmCIF secondary structure
    mmcif_dict = MMCIF2Dict.MMCIF2Dict(str(cif_filepath))
    mmcif_ss_dict = _parse_mmcif_secondary_structure(mmcif_dict)
    resources["mmcif_ss_dict"] = mmcif_ss_dict

    # Add MAX_ASA scale
    resources["max_asa_scale"] = _noah_cfg.MAX_ASA

    return resources


def get_ss_from_struct(
    df: pd.DataFrame,
    master_maps: dict[str, dict[int, tuple | None]],
    mmcif_ss_dict: dict[tuple[str, int], str],
) -> pd.Series:
    """Extract secondary structure assignments from mmCIF structure annotations."""
    def get_ss_for_row(row):
        species = row["species"]
        subunit = row["protein_subunit"]
        position = row["mutation_position"]
        map_key = f"{species}_{subunit}"

        if map_key not in master_maps:
            return np.nan

        alignment_map = master_maps[map_key]
        pdb_res_id = alignment_map.get(position)

        if pdb_res_id is None:
            return np.nan

        chain_id = _noah_cfg.SUBUNIT_TO_CHAIN[subunit]
        ss_key = (chain_id, pdb_res_id[1])
        return mmcif_ss_dict.get(ss_key, np.nan)

    return df.apply(get_ss_for_row, axis=1)


def get_ss_from_dssp(
    df: pd.DataFrame,
    master_maps: dict[str, dict[int, tuple | None]],
    dssp_dict: dict[tuple[str, tuple], tuple],
) -> pd.Series:
    """Extract secondary structure assignments from DSSP data."""
    def get_dssp_ss_for_row(row):
        species = row["species"]
        subunit = row["protein_subunit"]
        position = row["mutation_position"]
        map_key = f"{species}_{subunit}"

        if map_key not in master_maps:
            return np.nan

        alignment_map = master_maps[map_key]
        pdb_res_id = alignment_map.get(position)

        if pdb_res_id is None:
            return np.nan

        chain_id = _noah_cfg.SUBUNIT_TO_CHAIN[subunit]
        dssp_key = (chain_id, pdb_res_id)

        if dssp_key in dssp_dict:
            return dssp_dict[dssp_key][1]
        return np.nan

    return df.apply(get_dssp_ss_for_row, axis=1)


def get_rsa(
    df: pd.DataFrame,
    master_maps: dict[str, dict[int, tuple | None]],
    dssp_dict: dict[tuple[str, tuple], tuple],
    max_asa_scale: dict[str, float],
) -> pd.Series:
    """Calculate Relative Solvent Accessibility (RSA) from DSSP data."""
    def get_rsa_for_row(row):
        species = row["species"]
        subunit = row["protein_subunit"]
        position = row["mutation_position"]
        map_key = f"{species}_{subunit}"

        if map_key not in master_maps:
            return np.nan

        alignment_map = master_maps[map_key]
        pdb_res_id = alignment_map.get(position)

        if pdb_res_id is None:
            return np.nan

        chain_id = _noah_cfg.SUBUNIT_TO_CHAIN[subunit]
        dssp_key = (chain_id, pdb_res_id)

        if dssp_key not in dssp_dict:
            return np.nan

        dssp_data = dssp_dict[dssp_key]
        aa_code = dssp_data[0]
        asa_value = dssp_data[2]

        if aa_code.islower():
            aa_code = 'C'

        if aa_code not in max_asa_scale:
            return np.nan

        try:
            return float(asa_value) / max_asa_scale[aa_code]
        except (ValueError, ZeroDivisionError):
            return np.nan

    return df.apply(get_rsa_for_row, axis=1)


def get_cbeta_density(
    df: pd.DataFrame,
    master_maps: dict[str, dict[int, tuple | None]],
    structure: Structure,
) -> pd.Series:
    """Calculate C-beta density (number of Cβ atoms within 10 Å radius)."""
    # Pre-compute C-beta coordinates and build KDTree
    cb_coords = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if is_aa(residue):
                    if residue.resname == "GLY":
                        if "CA" in residue:
                            cb_coords.append(residue["CA"].coord)
                    else:
                        if "CB" in residue:
                            cb_coords.append(residue["CB"].coord)

    if not cb_coords:
        return pd.Series([np.nan] * len(df))

    cb_coords = np.array(cb_coords)
    kdtree = cKDTree(cb_coords)

    def get_cbeta_density_for_row(row):
        species = row["species"]
        subunit = row["protein_subunit"]
        position = row["mutation_position"]
        map_key = f"{species}_{subunit}"

        if map_key not in master_maps:
            return np.nan

        alignment_map = master_maps[map_key]
        pdb_res_id = alignment_map.get(position)

        if pdb_res_id is None:
            return np.nan

        chain_id = _noah_cfg.SUBUNIT_TO_CHAIN[subunit]

        try:
            pdb_chain = structure[0][chain_id]
            residue = pdb_chain[pdb_res_id]

            if residue.resname == "GLY":
                if "CA" not in residue:
                    return np.nan
                query_coord = residue["CA"].coord
            else:
                if "CB" not in residue:
                    return np.nan
                query_coord = residue["CB"].coord

            neighbors = kdtree.query_ball_point(query_coord, r=10.0)
            return len(neighbors) - 1  # Exclude self

        except (KeyError, Exception):
            return np.nan

    return df.apply(get_cbeta_density_for_row, axis=1)


def get_b_factor(
    df: pd.DataFrame,
    master_maps: dict[str, dict[int, tuple | None]],
    structure: Structure,
) -> pd.Series:
    """Calculate average B-factor for each residue."""
    # Pre-compute B-factors
    b_factors = {}
    chain_residues = {}

    for model in structure:
        for chain in model:
            chain_id = chain.id
            chain_residues[chain_id] = []
            for residue in chain:
                if is_aa(residue):
                    atom_b_factors = [atom.bfactor for atom in residue if atom.element != 'H']
                    avg_b_factor = np.mean(atom_b_factors) if atom_b_factors else np.nan
                    b_factors[(chain_id, residue.id)] = avg_b_factor
                    chain_residues[chain_id].append((residue.id, avg_b_factor))

    # Precompute chain medians
    chain_medians = {}
    for chain_id, res_list in chain_residues.items():
        values = [bf for _, bf in res_list if not np.isnan(bf)]
        chain_medians[chain_id] = float(np.median(values)) if values else np.nan

    def get_b_factor_for_row(row):
        species = row["species"]
        subunit = row["protein_subunit"]
        position = row["mutation_position"]
        map_key = f"{species}_{subunit}"

        if map_key not in master_maps:
            return np.nan

        alignment_map = master_maps[map_key]
        pdb_res_id = alignment_map.get(position)

        chain_id = _noah_cfg.SUBUNIT_TO_CHAIN.get(subunit)
        if chain_id is None:
            return np.nan

        value = b_factors.get((chain_id, pdb_res_id), np.nan)
        if not np.isnan(value):
            return value

        # Fallback 1: average B-factor of the immediately adjacent residues in the chain
        # (matches Noah's original get_beta_factor logic)
        res_list = chain_residues[chain_id]
        try:
            idx = [rid for rid, _ in res_list].index(pdb_res_id)
        except ValueError:
            idx = None
        neighbor_vals = []
        if idx is not None:
            if idx > 0:
                prev_val = res_list[idx - 1][1]
                if not np.isnan(prev_val):
                    neighbor_vals.append(prev_val)
            if idx < len(res_list) - 1:
                next_val = res_list[idx + 1][1]
                if not np.isnan(next_val):
                    neighbor_vals.append(next_val)
        if neighbor_vals:
            return float(np.mean(neighbor_vals))

        # Fallback 2: chain median
        return chain_medians.get(chain_id, np.nan)

    return df.apply(get_b_factor_for_row, axis=1)


def get_is_unmappable(
    df: pd.DataFrame, master_maps: dict[str, dict[int, tuple | None]]
) -> pd.Series:
    """Returns 1 if position is unmappable to PDB structure, 0 otherwise."""
    def is_unmappable(row):
        species = row["species"]
        subunit = row["protein_subunit"]
        position = row["mutation_position"]
        map_key = f"{species}_{subunit}"

        if map_key not in master_maps:
            return 1

        alignment_map = master_maps[map_key]
        pdb_res_id = alignment_map.get(position)
        return 0 if pdb_res_id is not None else 1

    return df.apply(is_unmappable, axis=1)


# =============================================================================
# PSEUDO-RESOLUTION (terminal IDR gaps)
# =============================================================================

def _compute_atom_boundaries(
    master_maps: dict[str, dict[int, tuple | None]],
) -> dict[str, tuple[int, int]]:
    """
    Compute the first and last UniProt positions that map to a PDB ATOM record
    for each species/subunit combination.

    These boundaries define the *terminal IDR zones*: positions that lie
    strictly outside [min_mapped, max_mapped] are N- or C-terminal disordered
    tails absent from the crystal/cryo-EM structure.  Positions within the
    range but still absent are internal loop gaps.

    Args:
        master_maps: Alignment maps returned by build_wildtype_to_structure_maps.
            master_maps[map_key][uniprot_pos] = pdb_residue_id | None

    Returns:
        Dict mapping map_key (e.g. "human_alpha") to (min_pos, max_pos) where
        both endpoints are 1-based UniProt positions with valid PDB hits.
        Keys with no mapped positions at all are omitted.
    """
    boundaries: dict[str, tuple[int, int]] = {}
    for map_key, alignment_map in master_maps.items():
        mapped_positions = [pos for pos, rid in alignment_map.items() if rid is not None]
        if mapped_positions:
            boundaries[map_key] = (min(mapped_positions), max(mapped_positions))
    return boundaries


def _compute_chain_maxes(structure: "Structure") -> dict[str, float]:
    """
    Compute the maximum per-residue B-factor for each chain in the structure.

    Terminal IDR residues are expected to be highly mobile/disordered.
    Assigning the chain maximum (rather than the median) reflects that these
    positions would likely have the highest observed B-factors were they
    resolved in the structure.

    Args:
        structure: Bio.PDB.Structure object.

    Returns:
        Dict mapping chain ID (e.g. "A") to the maximum mean per-residue
        B-factor across all amino-acid residues in that chain.  Chains with
        no valid B-factors map to NaN.
    """
    chain_maxes: dict[str, float] = {}
    for model in structure:
        for chain in model:
            chain_id = chain.id
            bf_vals: list[float] = []
            for residue in chain:
                if is_aa(residue):
                    heavy_bfs = [atom.bfactor for atom in residue if atom.element != "H"]
                    if heavy_bfs:
                        bf_vals.append(float(np.mean(heavy_bfs)))
            chain_maxes[chain_id] = float(np.max(bf_vals)) if bf_vals else np.nan
    return chain_maxes


def apply_pseudo_resolution(
    result_df: pd.DataFrame,
    df: pd.DataFrame,
    master_maps: dict[str, dict[int, tuple | None]],
    structure: "Structure",
) -> pd.DataFrame:
    """
    Apply pseudo-resolution to terminal IDR gap variants.

    Variants that are unmappable (``is_unmappable == 1``) AND whose UniProt
    position lies **outside** the ATOM-record range for their chain are
    classified as terminal IDR gaps.  These positions correspond to the
    cytoplasmic N- and C-terminal tails that are disordered in the structure.

    Pseudo-resolution assigns physically motivated feature values:

    * ``ss_dssp = "-"``  (coil; maps to integer 7 in NoahFeatureExtractor)
    * ``b_factor = chain_max``  (maximum observed B-factor in the chain)
    * ``is_unmappable = 0``  (pseudo-resolved — usable by the model)

    ``rsa`` and ``cbeta_density`` are left at their existing imputed values
    (``rsa = 1.0``, ``cbeta_density = 0``) because the existing Noah defaults
    already correctly represent disordered/exposed regions.

    Internal loop gaps (unmappable but within the ATOM range) are **not**
    modified.

    Args:
        result_df: Feature DataFrame returned by the individual ``get_*``
            functions; modified in-place and returned.
        df: Original variant DataFrame (same index as result_df).
        master_maps: Alignment maps from build_wildtype_to_structure_maps.
        structure: Bio.PDB.Structure used for chain max B-factor computation.

    Returns:
        result_df with terminal IDR gap rows updated.
    """
    boundaries = _compute_atom_boundaries(master_maps)
    chain_maxes = _compute_chain_maxes(structure)

    for idx, row in df.iterrows():
        if result_df.at[idx, "is_unmappable"] != 1:
            continue  # already mapped — nothing to do

        map_key = f"{row['species']}_{row['protein_subunit']}"
        position = row["mutation_position"]

        if map_key not in boundaries:
            continue  # no mapped positions at all for this species/subunit

        min_pos, max_pos = boundaries[map_key]
        if position < min_pos or position > max_pos:
            # Terminal IDR gap — apply pseudo-resolution
            chain_id = _noah_cfg.SUBUNIT_TO_CHAIN.get(row["protein_subunit"])
            result_df.at[idx, "ss_dssp"] = "-"
            result_df.at[idx, "b_factor"] = chain_maxes.get(chain_id, np.nan)
            result_df.at[idx, "is_unmappable"] = 0

    return result_df


def get_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract all structural features for a DataFrame of protein variants.

    Terminal IDR gap variants (positions outside the PDB ATOM range) receive
    pseudo-resolved features via ``apply_pseudo_resolution()``:
    ``ss_dssp="-"`` (coil), ``b_factor=chain_max``, ``is_unmappable=0``.
    Internal loop gap variants (within the ATOM range but absent) retain
    ``is_unmappable=1`` and structural NaNs.

    Args:
        df: DataFrame containing variant data

    Returns:
        DataFrame with structural features:
            - ss_mmcif: Secondary structure from mmCIF
            - ss_mmcif_sheet: Sheet ID from mmCIF
            - ss_dssp: DSSP secondary structure ("-" for terminal IDR gaps)
            - rsa: Relative solvent accessibility
            - cbeta_density: C-beta density (local packing)
            - b_factor: Temperature factor (chain_max for terminal IDR gaps)
            - is_unmappable: 1 only for internal loop gaps; 0 for mapped and
              pseudo-resolved terminal IDR variants
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is {type(df)}, but expected pd.DataFrame")

    # Load resources
    resources = load_data_resources()
    uniprot_seqs = load_uniprot_sequences()

    # Build alignment maps
    master_maps = build_wildtype_to_structure_maps(uniprot_seqs, resources["structure"])

    # Create result DataFrame
    result_df = pd.DataFrame(index=df.index)

    # Extract raw features (unmappable positions produce NaN / is_unmappable=1)
    result_df["ss_mmcif"] = get_ss_from_struct(
        df, master_maps, resources["mmcif_ss_dict"]["structure"]
    )
    result_df["ss_mmcif_sheet"] = get_ss_from_struct(
        df, master_maps, resources["mmcif_ss_dict"]["sheet_id"]
    )
    result_df["ss_dssp"] = get_ss_from_dssp(df, master_maps, resources["dssp_dict"])
    result_df["rsa"] = get_rsa(df, master_maps, resources["dssp_dict"], resources["max_asa_scale"])
    result_df["cbeta_density"] = get_cbeta_density(df, master_maps, resources["structure"])
    result_df["b_factor"] = get_b_factor(df, master_maps, resources["structure"])
    result_df["is_unmappable"] = get_is_unmappable(df, master_maps)

    # Apply pseudo-resolution for terminal IDR gap variants
    from vep.config import PSEUDO_RESOLUTION
    if PSEUDO_RESOLUTION:
        result_df = apply_pseudo_resolution(
            result_df, df, master_maps, resources["structure"]
        )

    return result_df
