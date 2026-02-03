"""
Position-based feature extraction using MSA alignment.

This module provides functions to generate aligned positions based on
multiple sequence alignment (MSA) of wildtype sequences.
"""

import io
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

from vep.features.noah_features.config import WILDTYPE_MSA_FILE, WILDTYPE_FASTA_DIR


def load_uniprot_sequences(fasta_dir: Optional[Path] = None) -> dict[str, SeqRecord]:
    """
    Load UniProt sequences from FASTA files.

    Args:
        fasta_dir: Path to the directory containing FASTA files

    Returns:
        Dictionary mapping sequence keys to SeqRecord objects
    """
    if fasta_dir is None:
        fasta_dir = WILDTYPE_FASTA_DIR
    
    fasta_dir = Path(fasta_dir)

    uniprot_files = {
        "human_alpha": "human_alpha.fasta",
        "human_beta": "human_beta.fasta",
        "human_gamma": "human_gamma.fasta",
        "mouse_alpha": "mouse_alpha.fasta",
        "mouse_beta": "mouse_beta.fasta",
        "mouse_gamma": "mouse_gamma.fasta",
    }

    uniprot_seqs = {}
    for key, filename in uniprot_files.items():
        filepath = fasta_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"UniProt FASTA file not found: {filepath}")

        with open(filepath, "r") as f:
            seq_record = SeqIO.read(f, "fasta")
            uniprot_seqs[key] = seq_record

    return uniprot_seqs


def get_msa(file_path: Optional[Path] = None) -> list[SeqRecord]:
    """
    Load the multiple sequence alignment (MSA) from file.

    Args:
        file_path: Path to the MSA file

    Returns:
        List of SeqRecord objects representing the aligned sequences
    """
    if file_path is None:
        file_path = WILDTYPE_MSA_FILE
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(
            f"MSA file not found: {file_path}. "
            "The wildtype_msa.fasta file should be in data/processed/"
        )

    return list(SeqIO.parse(file_path, "fasta"))


def build_all_wildtype_msa_maps(
    uniprot_seqs: dict[str, SeqRecord]
) -> dict[str, dict[str, dict[int, int]]]:
    """
    Create alignment-based mapping from UniProt wildtype sequences to MSA positions.

    This function loads a pre-computed MSA and builds a map that translates
    a residue's original position to its corresponding column index in the
    aligned MSA.

    Args:
        uniprot_seqs: Dictionary of the original, unaligned UniProt sequence records

    Returns:
        Nested dictionary: msa_maps[species][subunit][original_position] = aligned_position
    """
    msa = get_msa()
    msa_maps: dict[str, dict[str, dict[int, int]]] = {}

    for seq_key, original_seq_record in uniprot_seqs.items():
        if not seq_key or not original_seq_record:
            continue

        species, subunit = seq_key.split("_", 1)
        if species not in msa_maps:
            msa_maps[species] = {}

        # Find matching MSA sequence by checking if MSA id is substring of FASTA id
        aligned_seq = None
        for msa_seq in msa:
            if msa_seq.id and original_seq_record.id and msa_seq.id in original_seq_record.id:
                aligned_seq = msa_seq
                break

        if not aligned_seq:
            print(f"Warning: No aligned sequence found for {original_seq_record.id}")
            continue

        # Build position mapping
        position_map: dict[int, int] = {}
        unaligned_pos = 1
        for aligned_pos, residue in enumerate(str(aligned_seq.seq), 1):
            if residue != "-":
                position_map[unaligned_pos] = aligned_pos
                unaligned_pos += 1

        msa_maps[species][subunit] = position_map

    return msa_maps


def generate_aligned_positions(
    df: pd.DataFrame,
    msa_maps: Optional[dict[str, dict[str, dict[int, int]]]] = None
) -> pd.Series:
    """
    Generate aligned positions for the DataFrame using MSA mapping.

    Args:
        df: DataFrame containing mutation data with species, protein_subunit, mutation_position
        msa_maps: Optional pre-computed MSA maps. If None, will be computed.

    Returns:
        Series containing 'aligned_position' values
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df is {type(df)}, but expected pd.DataFrame")

    # Load sequences and build MSA maps if not provided
    if msa_maps is None:
        sequences = load_uniprot_sequences()
        msa_maps = build_all_wildtype_msa_maps(sequences)

    # Map positions
    aligned_positions = []
    for _, row in df.iterrows():
        species = str(row.get("species", "")).lower()
        subunit = str(row.get("protein_subunit", "")).lower()
        position = int(row.get("mutation_position", 0))

        position_map = msa_maps.get(species, {}).get(subunit, {})
        aligned_pos = position_map.get(position)
        aligned_positions.append(aligned_pos)

    return pd.Series(aligned_positions, index=df.index, name="aligned_position")
