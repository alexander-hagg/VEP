#!/usr/bin/env python
"""
Generate Species Comparison Report for VEP Project.

This script analyzes the distribution of mutations between human and mouse ENaC,
using multiple sequence alignment (MSA) to map positions between species.

Key analyses:
1. Position mapping between human and mouse via Clustal Omega MSA
2. Distribution of mutations across aligned positions
3. Effect comparison at equivalent positions
4. Conserved vs divergent region analysis
5. Implications for cross-species transfer learning
"""
from __future__ import annotations

import base64
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 100


# =============================================================================
# CONSTANTS
# =============================================================================

SUBUNITS = ['alpha', 'beta', 'gamma']
SPECIES = ['human', 'mouse']

EFFECT_LABELS = {
    'loss-of-function': 'Loss of Function',
    'no-net-effect': 'No Net Effect', 
    'gain-of-function': 'Gain of Function',
}

EFFECT_COLORS = {
    'loss-of-function': '#e74c3c',
    'no-net-effect': '#95a5a6',
    'gain-of-function': '#2ecc71',
}

SUBUNIT_COLORS = {
    'alpha': '#3498db',
    'beta': '#e74c3c',
    'gamma': '#2ecc71',
}

# Map sequence IDs from MSA to our naming convention
MSA_ID_MAP = {
    'SCNNA_HUMAN': ('human', 'alpha'),
    'SCNNB_HUMAN': ('human', 'beta'),
    'SCNNG_HUMAN': ('human', 'gamma'),
    'SCNNA_MOUSE': ('mouse', 'alpha'),
    'SCNNB_MOUSE': ('mouse', 'beta'),
    'SCNNG_MOUSE': ('mouse', 'gamma'),
}


# =============================================================================
# MSA LOADING AND POSITION MAPPING
# =============================================================================

def load_msa(msa_path: Path) -> dict[str, SeqRecord]:
    """
    Load multiple sequence alignment from FASTA file.
    
    Parameters
    ----------
    msa_path : Path
        Path to the MSA FASTA file
    
    Returns
    -------
    dict
        Dictionary mapping (species, subunit) to SeqRecord
    """
    if not msa_path.exists():
        raise FileNotFoundError(f"MSA file not found: {msa_path}")
    
    msa_dict = {}
    for record in SeqIO.parse(msa_path, "fasta"):
        # Extract the ID (e.g., "SCNNA_HUMAN" from full description)
        seq_id = record.id.split()[0]
        if seq_id in MSA_ID_MAP:
            species, subunit = MSA_ID_MAP[seq_id]
            msa_dict[(species, subunit)] = record
    
    return msa_dict


def build_position_mapping(
    aligned_seq: str,
) -> tuple[dict[int, int], dict[int, int]]:
    """
    Build bidirectional position mapping from aligned sequence.
    
    Parameters
    ----------
    aligned_seq : str
        Aligned sequence with gaps (-)
    
    Returns
    -------
    tuple
        (unaligned_to_aligned, aligned_to_unaligned) dictionaries
        Both use 1-based indexing
    """
    unaligned_to_aligned = {}  # Original position -> MSA column
    aligned_to_unaligned = {}  # MSA column -> Original position
    
    unaligned_pos = 0
    for aligned_pos, residue in enumerate(aligned_seq, 1):
        if residue != '-':
            unaligned_pos += 1
            unaligned_to_aligned[unaligned_pos] = aligned_pos
            aligned_to_unaligned[aligned_pos] = unaligned_pos
    
    return unaligned_to_aligned, aligned_to_unaligned


def build_species_position_maps(
    msa_dict: dict[str, SeqRecord],
) -> dict[str, dict[str, dict]]:
    """
    Build position mappings for all species and subunits.
    
    Returns nested dict: species -> subunit -> {
        'to_aligned': position -> msa_column,
        'from_aligned': msa_column -> position,
        'sequence': original sequence without gaps,
        'aligned_sequence': sequence with gaps
    }
    """
    maps = defaultdict(dict)
    
    for (species, subunit), record in msa_dict.items():
        aligned_seq = str(record.seq)
        to_aligned, from_aligned = build_position_mapping(aligned_seq)
        
        maps[species][subunit] = {
            'to_aligned': to_aligned,
            'from_aligned': from_aligned,
            'sequence': aligned_seq.replace('-', ''),
            'aligned_sequence': aligned_seq,
        }
    
    return dict(maps)


def map_mouse_to_human_position(
    mouse_pos: int,
    subunit: str,
    position_maps: dict,
) -> Optional[int]:
    """
    Map a mouse position to the equivalent human position via MSA.
    
    Parameters
    ----------
    mouse_pos : int
        Position in mouse sequence (1-based)
    subunit : str
        Subunit name (alpha, beta, gamma)
    position_maps : dict
        Position maps from build_species_position_maps()
    
    Returns
    -------
    int or None
        Equivalent human position, or None if position maps to a gap
    """
    if subunit not in position_maps.get('mouse', {}):
        return None
    if subunit not in position_maps.get('human', {}):
        return None
    
    mouse_map = position_maps['mouse'][subunit]
    human_map = position_maps['human'][subunit]
    
    # Mouse position -> MSA column
    msa_col = mouse_map['to_aligned'].get(mouse_pos)
    if msa_col is None:
        return None
    
    # MSA column -> Human position (may be None if gap)
    human_pos = human_map['from_aligned'].get(msa_col)
    return human_pos


def map_human_to_mouse_position(
    human_pos: int,
    subunit: str,
    position_maps: dict,
) -> Optional[int]:
    """Map a human position to the equivalent mouse position via MSA."""
    if subunit not in position_maps.get('human', {}):
        return None
    if subunit not in position_maps.get('mouse', {}):
        return None
    
    human_map = position_maps['human'][subunit]
    mouse_map = position_maps['mouse'][subunit]
    
    # Human position -> MSA column
    msa_col = human_map['to_aligned'].get(human_pos)
    if msa_col is None:
        return None
    
    # MSA column -> Mouse position
    mouse_pos = mouse_map['from_aligned'].get(msa_col)
    return mouse_pos


def get_residue_at_position(
    species: str,
    subunit: str,
    position: int,
    position_maps: dict,
) -> Optional[str]:
    """Get the amino acid at a specific position."""
    if species not in position_maps:
        return None
    if subunit not in position_maps[species]:
        return None
    
    seq = position_maps[species][subunit]['sequence']
    if 1 <= position <= len(seq):
        return seq[position - 1]  # Convert to 0-based
    return None


# =============================================================================
# MUTATION DATA ANALYSIS
# =============================================================================

def load_mutation_data(data_path: Path) -> pd.DataFrame:
    """Load mutation data from CSV."""
    df = pd.read_csv(data_path, sep=';')
    # Standardize column names
    df.columns = df.columns.str.lower().str.strip()
    return df


def analyze_aligned_positions(
    df: pd.DataFrame,
    position_maps: dict,
) -> pd.DataFrame:
    """
    Add aligned position information to mutation dataframe.
    
    Adds columns:
    - aligned_pos: MSA column position
    - equivalent_pos: Position in other species (human->mouse or mouse->human)
    - equivalent_aa: Wildtype AA at equivalent position in other species
    - position_conserved: Whether the wildtype AA is same in both species
    """
    results = []
    
    for _, row in df.iterrows():
        species = row['species'].lower()
        subunit = row['protein_subunit'].lower()
        pos = int(row['mutation_position'])
        wt_aa = row['wildtype_aa']
        
        # Get aligned position
        if species in position_maps and subunit in position_maps[species]:
            aligned_pos = position_maps[species][subunit]['to_aligned'].get(pos)
        else:
            aligned_pos = None
        
        # Get equivalent position in other species
        other_species = 'human' if species == 'mouse' else 'mouse'
        if species == 'mouse':
            equiv_pos = map_mouse_to_human_position(pos, subunit, position_maps)
        else:
            equiv_pos = map_human_to_mouse_position(pos, subunit, position_maps)
        
        # Get AA at equivalent position
        equiv_aa = None
        if equiv_pos is not None:
            equiv_aa = get_residue_at_position(other_species, subunit, equiv_pos, position_maps)
        
        # Check conservation
        position_conserved = (wt_aa == equiv_aa) if equiv_aa else None
        
        results.append({
            **row.to_dict(),
            'aligned_pos': aligned_pos,
            'equivalent_pos': equiv_pos,
            'equivalent_species': other_species,
            'equivalent_aa': equiv_aa,
            'position_conserved': position_conserved,
        })
    
    return pd.DataFrame(results)


def find_overlapping_positions(df_aligned: pd.DataFrame) -> pd.DataFrame:
    """
    Find positions where both species have mutations at aligned positions.
    """
    # Group by subunit and aligned position
    grouped = df_aligned.groupby(['protein_subunit', 'aligned_pos'])
    
    overlaps = []
    for (subunit, aligned_pos), group in grouped:
        if aligned_pos is None:
            continue
        
        species_present = group['species'].unique()
        if len(species_present) == 2:  # Both human and mouse
            human_rows = group[group['species'] == 'human']
            mouse_rows = group[group['species'] == 'mouse']
            
            overlaps.append({
                'subunit': subunit,
                'aligned_pos': aligned_pos,
                'human_pos': human_rows['mutation_position'].iloc[0],
                'mouse_pos': mouse_rows['mutation_position'].iloc[0],
                'human_wt': human_rows['wildtype_aa'].iloc[0],
                'mouse_wt': mouse_rows['wildtype_aa'].iloc[0],
                'conserved': human_rows['wildtype_aa'].iloc[0] == mouse_rows['wildtype_aa'].iloc[0],
                'human_variants': list(human_rows['variant_aa'].unique()),
                'mouse_variants': list(mouse_rows['variant_aa'].unique()),
                'human_effects': list(human_rows['effect'].unique()),
                'mouse_effects': list(mouse_rows['effect'].unique()),
                'n_human_mutations': len(human_rows),
                'n_mouse_mutations': len(mouse_rows),
            })
    
    return pd.DataFrame(overlaps)


def compute_sequence_identity(
    position_maps: dict,
    subunit: str,
) -> dict:
    """
    Compute sequence identity between human and mouse for a subunit.
    """
    if subunit not in position_maps.get('human', {}):
        return {}
    if subunit not in position_maps.get('mouse', {}):
        return {}
    
    human_aligned = position_maps['human'][subunit]['aligned_sequence']
    mouse_aligned = position_maps['mouse'][subunit]['aligned_sequence']
    
    # Ensure same length
    if len(human_aligned) != len(mouse_aligned):
        return {}
    
    identical = 0
    aligned = 0
    gaps = 0
    
    for h, m in zip(human_aligned, mouse_aligned):
        if h == '-' and m == '-':
            continue
        elif h == '-' or m == '-':
            gaps += 1
        else:
            aligned += 1
            if h == m:
                identical += 1
    
    return {
        'subunit': subunit,
        'human_length': len(human_aligned.replace('-', '')),
        'mouse_length': len(mouse_aligned.replace('-', '')),
        'alignment_length': len(human_aligned),
        'identical_positions': identical,
        'aligned_positions': aligned,
        'gap_positions': gaps,
        'sequence_identity': identical / aligned if aligned > 0 else 0,
    }


def analyze_conservation_windows(
    position_maps: dict,
    subunit: str,
    window_size: int = 20,
) -> list[dict]:
    """
    Analyze sequence conservation in sliding windows.
    """
    if subunit not in position_maps.get('human', {}):
        return []
    if subunit not in position_maps.get('mouse', {}):
        return []
    
    human_aligned = position_maps['human'][subunit]['aligned_sequence']
    mouse_aligned = position_maps['mouse'][subunit]['aligned_sequence']
    
    windows = []
    for start in range(0, len(human_aligned) - window_size + 1, window_size // 2):
        end = start + window_size
        h_window = human_aligned[start:end]
        m_window = mouse_aligned[start:end]
        
        identical = sum(1 for h, m in zip(h_window, m_window) if h == m and h != '-')
        aligned = sum(1 for h, m in zip(h_window, m_window) if h != '-' and m != '-')
        
        windows.append({
            'start': start + 1,
            'end': end,
            'identity': identical / aligned if aligned > 0 else 0,
            'aligned_residues': aligned,
        })
    
    return windows


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64-encoded PNG."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f'data:image/png;base64,{img_base64}'


def plot_species_distribution(df: pd.DataFrame) -> str:
    """Plot overall species distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # By species
    ax = axes[0]
    species_counts = df['species'].value_counts()
    colors = ['#3498db', '#e74c3c']
    ax.pie(species_counts, labels=species_counts.index, autopct='%1.1f%%',
           colors=colors, startangle=90)
    ax.set_title('Mutations by Species')
    
    # By species and subunit
    ax = axes[1]
    pivot = df.groupby(['species', 'protein_subunit']).size().unstack(fill_value=0)
    pivot.plot(kind='bar', ax=ax, color=[SUBUNIT_COLORS.get(s, '#999') for s in pivot.columns])
    ax.set_xlabel('Species')
    ax.set_ylabel('Number of Mutations')
    ax.set_title('Mutations by Species and Subunit')
    ax.legend(title='Subunit')
    ax.tick_params(axis='x', rotation=0)
    
    # By species and effect
    ax = axes[2]
    pivot = df.groupby(['species', 'effect']).size().unstack(fill_value=0)
    effect_order = ['loss-of-function', 'no-net-effect', 'gain-of-function']
    pivot = pivot.reindex(columns=[e for e in effect_order if e in pivot.columns])
    pivot.plot(kind='bar', ax=ax, color=[EFFECT_COLORS.get(e, '#999') for e in pivot.columns])
    ax.set_xlabel('Species')
    ax.set_ylabel('Number of Mutations')
    ax.set_title('Mutations by Species and Effect')
    ax.legend(title='Effect', labels=[EFFECT_LABELS.get(e, e) for e in pivot.columns])
    ax.tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    return fig_to_base64(fig)


def plot_position_distribution(df: pd.DataFrame) -> str:
    """Plot mutation position distribution by species."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, subunit in enumerate(SUBUNITS):
        ax = axes[idx]
        subunit_df = df[df['protein_subunit'] == subunit]
        
        for species in ['human', 'mouse']:
            species_df = subunit_df[subunit_df['species'] == species]
            if len(species_df) > 0:
                ax.hist(species_df['mutation_position'], bins=30, alpha=0.5,
                       label=f'{species.capitalize()} (n={len(species_df)})',
                       color='#3498db' if species == 'human' else '#e74c3c')
        
        ax.set_xlabel('Position')
        ax.set_ylabel('Count')
        ax.set_title(f'{subunit.capitalize()} Subunit')
        ax.legend()
    
    fig.suptitle('Mutation Position Distribution by Subunit', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig_to_base64(fig)


def plot_conservation_analysis(
    df_aligned: pd.DataFrame,
    position_maps: dict,
) -> str:
    """Plot conservation analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Conservation at mutation sites
    ax = axes[0, 0]
    conservation = df_aligned.groupby(['species', 'position_conserved']).size().unstack(fill_value=0)
    conservation.plot(kind='bar', ax=ax, color=['#e74c3c', '#2ecc71'])
    ax.set_xlabel('Species')
    ax.set_ylabel('Number of Mutations')
    ax.set_title('Mutations at Conserved vs Non-Conserved Positions')
    ax.legend(['Non-Conserved', 'Conserved'])
    ax.tick_params(axis='x', rotation=0)
    
    # 2. Sequence identity by subunit
    ax = axes[0, 1]
    identities = []
    for subunit in SUBUNITS:
        stats = compute_sequence_identity(position_maps, subunit)
        if stats:
            identities.append(stats)
    
    if identities:
        identity_df = pd.DataFrame(identities)
        ax.bar(identity_df['subunit'], identity_df['sequence_identity'] * 100,
               color=[SUBUNIT_COLORS[s] for s in identity_df['subunit']])
        ax.set_xlabel('Subunit')
        ax.set_ylabel('Sequence Identity (%)')
        ax.set_title('Human-Mouse Sequence Identity by Subunit')
        ax.set_ylim(0, 100)
        for i, row in identity_df.iterrows():
            ax.text(i, row['sequence_identity'] * 100 + 2, 
                   f"{row['sequence_identity']*100:.1f}%", ha='center')
    
    # 3. Effect comparison at conserved vs non-conserved positions
    ax = axes[1, 0]
    conserved_effects = df_aligned[df_aligned['position_conserved'] == True].groupby('effect').size()
    non_conserved_effects = df_aligned[df_aligned['position_conserved'] == False].groupby('effect').size()
    
    x = np.arange(3)
    width = 0.35
    effect_order = ['loss-of-function', 'no-net-effect', 'gain-of-function']
    
    conserved_vals = [conserved_effects.get(e, 0) for e in effect_order]
    non_conserved_vals = [non_conserved_effects.get(e, 0) for e in effect_order]
    
    ax.bar(x - width/2, conserved_vals, width, label='Conserved', color='#2ecc71', alpha=0.8)
    ax.bar(x + width/2, non_conserved_vals, width, label='Non-Conserved', color='#e74c3c', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([EFFECT_LABELS[e] for e in effect_order], rotation=15, ha='right')
    ax.set_ylabel('Number of Mutations')
    ax.set_title('Effect Distribution by Position Conservation')
    ax.legend()
    
    # 4. Mutations with equivalent position mapping
    ax = axes[1, 1]
    mapping_status = df_aligned['equivalent_pos'].apply(
        lambda x: 'Maps to Position' if pd.notna(x) else 'Maps to Gap'
    )
    mapping_counts = mapping_status.value_counts()
    ax.pie(mapping_counts, labels=mapping_counts.index, autopct='%1.1f%%',
           colors=['#2ecc71', '#e74c3c'], startangle=90)
    ax.set_title('Mutation Positions: Mapping to Other Species')
    
    plt.tight_layout()
    return fig_to_base64(fig)


def plot_aligned_position_heatmap(
    df_aligned: pd.DataFrame,
    subunit: str,
) -> str:
    """Plot heatmap of mutations at aligned positions."""
    subunit_df = df_aligned[df_aligned['protein_subunit'] == subunit].copy()
    
    if len(subunit_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f'No mutations for {subunit} subunit', 
                ha='center', va='center', fontsize=14)
        ax.axis('off')
        return fig_to_base64(fig)
    
    # Create position bins
    max_pos = subunit_df['aligned_pos'].dropna().max()
    bin_size = 50
    subunit_df['pos_bin'] = (subunit_df['aligned_pos'] // bin_size) * bin_size
    
    # Pivot for heatmap
    pivot = subunit_df.groupby(['species', 'pos_bin']).size().unstack(fill_value=0)
    
    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(pivot, annot=True, fmt='d', cmap='YlOrRd', ax=ax)
    ax.set_xlabel('Aligned Position (binned)')
    ax.set_ylabel('Species')
    ax.set_title(f'{subunit.capitalize()} Subunit: Mutation Density Along Aligned Sequence')
    
    plt.tight_layout()
    return fig_to_base64(fig)


def plot_overlapping_positions(overlaps_df: pd.DataFrame) -> str:
    """Plot analysis of overlapping mutation positions."""
    if len(overlaps_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, 'No overlapping positions found', 
                ha='center', va='center', fontsize=14)
        ax.axis('off')
        return fig_to_base64(fig)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. Overlaps by subunit
    ax = axes[0]
    subunit_counts = overlaps_df['subunit'].value_counts()
    ax.bar(subunit_counts.index, subunit_counts.values,
           color=[SUBUNIT_COLORS.get(s, '#999') for s in subunit_counts.index])
    ax.set_xlabel('Subunit')
    ax.set_ylabel('Number of Overlapping Positions')
    ax.set_title('Overlapping Positions by Subunit')
    
    # 2. Conserved vs non-conserved at overlaps
    ax = axes[1]
    conserved = overlaps_df['conserved'].value_counts()
    ax.pie(conserved, labels=['Non-Conserved', 'Conserved'] if False in conserved.index else ['Conserved'],
           autopct='%1.1f%%', colors=['#e74c3c', '#2ecc71'], startangle=90)
    ax.set_title('Conservation at Overlapping Positions')
    
    # 3. Effect concordance
    ax = axes[2]
    concordant = 0
    discordant = 0
    for _, row in overlaps_df.iterrows():
        h_effects = set(row['human_effects'])
        m_effects = set(row['mouse_effects'])
        if h_effects == m_effects:
            concordant += 1
        elif h_effects & m_effects:  # Some overlap
            concordant += 0.5
            discordant += 0.5
        else:
            discordant += 1
    
    ax.bar(['Concordant', 'Discordant'], [concordant, discordant],
           color=['#2ecc71', '#e74c3c'])
    ax.set_ylabel('Number of Positions')
    ax.set_title('Effect Agreement at Overlapping Positions')
    
    plt.tight_layout()
    return fig_to_base64(fig)


# =============================================================================
# HTML REPORT GENERATION
# =============================================================================

def generate_html_report(
    df: pd.DataFrame,
    df_aligned: pd.DataFrame,
    overlaps_df: pd.DataFrame,
    position_maps: dict,
    output_path: Path,
) -> None:
    """Generate the full HTML report."""
    
    # Compute statistics
    n_human = len(df[df['species'] == 'human'])
    n_mouse = len(df[df['species'] == 'mouse'])
    n_total = len(df)
    
    # Sequence identities
    identities = {}
    for subunit in SUBUNITS:
        stats = compute_sequence_identity(position_maps, subunit)
        if stats:
            identities[subunit] = stats
    
    # Conservation stats
    n_conserved = df_aligned['position_conserved'].sum()
    n_not_conserved = (~df_aligned['position_conserved']).sum()
    n_maps_to_position = df_aligned['equivalent_pos'].notna().sum()
    
    # Generate plots
    species_dist_plot = plot_species_distribution(df)
    position_dist_plot = plot_position_distribution(df)
    conservation_plot = plot_conservation_analysis(df_aligned, position_maps)
    overlaps_plot = plot_overlapping_positions(overlaps_df)
    
    heatmap_plots = {}
    for subunit in SUBUNITS:
        heatmap_plots[subunit] = plot_aligned_position_heatmap(df_aligned, subunit)
    
    # Create overlaps table
    overlaps_table_rows = ""
    for _, row in overlaps_df.iterrows():
        effect_match = "✓" if set(row['human_effects']) == set(row['mouse_effects']) else "✗"
        overlaps_table_rows += f"""
        <tr>
            <td>{row['subunit']}</td>
            <td>{row['aligned_pos']}</td>
            <td>{row['human_pos']}</td>
            <td>{row['mouse_pos']}</td>
            <td>{row['human_wt']}</td>
            <td>{row['mouse_wt']}</td>
            <td>{'✓' if row['conserved'] else '✗'}</td>
            <td>{', '.join(row['human_effects'])}</td>
            <td>{', '.join(row['mouse_effects'])}</td>
            <td>{effect_match}</td>
        </tr>
        """
    
    # Build HTML
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ENaC Species Comparison Report</title>
    <style>
        :root {{
            --primary: #3498db;
            --secondary: #2c3e50;
            --success: #2ecc71;
            --warning: #f39c12;
            --danger: #e74c3c;
            --light: #ecf0f1;
            --dark: #2c3e50;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        
        header {{
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        
        h1 {{ margin: 0; font-size: 2.2rem; }}
        h2 {{ color: var(--secondary); border-bottom: 2px solid var(--primary); padding-bottom: 10px; }}
        h3 {{ color: var(--dark); }}
        
        .summary-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .card {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            text-align: center;
        }}
        
        .card h3 {{ margin-top: 0; color: var(--secondary); font-size: 0.9rem; }}
        .card .metric {{ font-size: 2.5rem; font-weight: bold; color: var(--primary); }}
        .card .detail {{ font-size: 0.85rem; color: #666; margin-top: 5px; }}
        
        .card.human {{ border-left: 4px solid #3498db; }}
        .card.mouse {{ border-left: 4px solid #e74c3c; }}
        .card.identity {{ border-left: 4px solid #2ecc71; }}
        
        section {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }}
        
        .plot-container {{
            text-align: center;
            margin: 20px 0;
        }}
        
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 5px;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 0.9rem;
        }}
        
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        
        th {{
            background: var(--secondary);
            color: white;
            cursor: pointer;
        }}
        
        th:hover {{ background: var(--primary); }}
        
        tr:hover {{ background: #f5f5f5; }}
        
        .highlight {{ background: #fff3cd; }}
        
        .key-finding {{
            background: linear-gradient(to right, #e8f4f8, white);
            border-left: 4px solid var(--primary);
            padding: 15px 20px;
            margin: 15px 0;
            border-radius: 0 5px 5px 0;
        }}
        
        .key-finding h4 {{
            margin: 0 0 10px 0;
            color: var(--secondary);
        }}
        
        .implication {{
            background: linear-gradient(to right, #fef3e2, white);
            border-left: 4px solid var(--warning);
            padding: 15px 20px;
            margin: 15px 0;
            border-radius: 0 5px 5px 0;
        }}
        
        footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.85rem;
        }}
    </style>
</head>
<body>
    <header>
        <h1>🧬 ENaC Species Comparison Report</h1>
        <p>Analysis of Human vs Mouse Mutation Distribution and Cross-Species Position Mapping</p>
        <p style="font-size: 0.9rem; opacity: 0.8;">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
    </header>
    
    <!-- Biology Background for ML Experts -->
    <section>
        <h2>📚 Background: Understanding Proteins for ML Experts</h2>
        
        <div class="key-finding">
            <h4>🧬 What is ENaC?</h4>
            <p><strong>ENaC (Epithelial Sodium Channel)</strong> is a protein "gate" in cell membranes that controls 
            how much sodium (Na⁺) enters cells. Think of it like a smart valve in your kidney and lungs.</p>
            <ul>
                <li><strong>Function:</strong> Controls blood pressure and fluid balance by regulating sodium absorption</li>
                <li><strong>Structure:</strong> Made of 3 protein chains (subunits): <strong>Alpha (α)</strong>, <strong>Beta (β)</strong>, and <strong>Gamma (γ)</strong></li>
                <li><strong>Pathology:</strong> Mutations can cause the valve to be "stuck open" (<em>gain-of-function</em> → hypertension) 
                    or "stuck closed" (<em>loss-of-function</em> → hypotension)</li>
            </ul>
        </div>
        
        <div class="key-finding">
            <h4>🔤 What is a Protein Sequence?</h4>
            <p>Proteins are chains of <strong>amino acids</strong> (like letters in a word). There are 20 different 
            amino acids, each represented by a single letter (A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y).</p>
            <ul>
                <li><strong>Sequence:</strong> A string like "MGSV<span style="color:red;">R</span>KLPV..." where each letter is one amino acid</li>
                <li><strong>Position:</strong> Where in the chain the amino acid sits (position 1, 2, 3, ...)</li>
                <li><strong>Mutation:</strong> When one amino acid is replaced by another at a specific position (e.g., R→K at position 5)</li>
                <li><strong>Wildtype (WT):</strong> The "normal" or reference version of the sequence (before mutation)</li>
            </ul>
            <p><em>ML Analogy:</em> Think of a protein sequence as a 1D input where each token is one of 20 possible amino acids.</p>
        </div>
        
        <div class="key-finding">
            <h4>🔀 What is Sequence Alignment (MSA)?</h4>
            <p><strong>Multiple Sequence Alignment (MSA)</strong> is like finding the best way to line up two or more 
            sentences that evolved from a common ancestor. We use a tool called <strong>Clustal Omega</strong> to do this.</p>
            
            <div style="background: #f8f9fa; padding: 15px; border-radius: 5px; font-family: monospace; margin: 10px 0;">
                <strong>Alignment Example:</strong><br>
                Human: M--GSVRK<br>
                Mouse: MLLGSVRK<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*  *****  (stars = identical)
            </div>
            
            <ul>
                <li><strong>Gap (-):</strong> Indicates an insertion or deletion during evolution. Mouse has "LL" that human doesn't have.</li>
                <li><strong>Aligned Position:</strong> Column number in the alignment (both "G"s are at aligned position 4)</li>
                <li><strong>Why align?</strong> To find <em>equivalent positions</em> between species. Mouse position 4 (L) has NO human equivalent (it's a gap).</li>
            </ul>
            <p><em>ML Analogy:</em> Alignment is like tokenization that handles variable-length inputs by adding padding tokens (gaps).</p>
        </div>
        
        <div class="key-finding">
            <h4>🔄 Position Mapping: The Key to Transfer Learning</h4>
            <p>Because sequences have different lengths, we can't directly compare "position 100 in human" with "position 100 in mouse."
            Instead, we use the alignment to <strong>map positions</strong>:</p>
            
            <div style="background: #f8f9fa; padding: 15px; border-radius: 5px; margin: 10px 0;">
                <strong>Mapping Process:</strong><br>
                1. Find mutation at <em>mouse position 105</em><br>
                2. Look up which alignment column contains mouse position 105 → <em>column 135</em><br>
                3. Find which human position is in column 135 → <em>human position 103</em><br>
                4. Now we can compare mouse mutation at 105 with human mutations at equivalent position 103!
            </div>
            
            <p><em>ML Implication:</em> When encoding position as a feature, use <strong>aligned position</strong> (column number) 
            instead of raw position. This creates comparable features across species.</p>
        </div>
        
        <div class="key-finding">
            <h4>🎯 What is Conservation?</h4>
            <p><strong>Conservation</strong> means the amino acid is the <em>same</em> in both species at an aligned position.
            Evolution preserved it because it's important for function.</p>
            <ul>
                <li><strong>Conserved position:</strong> Human has Arginine (R), Mouse also has R → Same effect expected from mutations</li>
                <li><strong>Divergent position:</strong> Human has R, Mouse has Lysine (K) → Effects might differ</li>
                <li><strong>Gap position:</strong> One species has an amino acid, the other has a deletion → No comparison possible</li>
            </ul>
            <p><em>ML Implication:</em> Mutations at <strong>conserved positions</strong> should have the most transferable labels between species.</p>
        </div>
        
        <div class="implication">
            <h4>🤖 Why This Matters for Your ML Model</h4>
            <p>You're trying to predict whether a mutation causes gain-of-function, loss-of-function, or no effect.
            With only <strong>85 human samples</strong> (your target), you want to leverage <strong>238 mouse samples</strong> 
            to improve generalization. This report analyzes whether mouse data can help by examining:</p>
            <ol>
                <li>How similar are human and mouse ENaC sequences? (High identity = similar patterns)</li>
                <li>Do mutations occur at equivalent positions? (Can mouse data inform human positions?)</li>
                <li>Are mutation sites conserved? (Same wildtype = most transferable labels)</li>
            </ol>
        </div>
    </section>
    
    <!-- Executive Summary -->
    <div class="summary-cards">
        <div class="card human">
            <h3>Human Mutations</h3>
            <div class="metric">{n_human}</div>
            <div class="detail">{n_human/n_total*100:.1f}% of dataset</div>
        </div>
        <div class="card mouse">
            <h3>Mouse Mutations</h3>
            <div class="metric">{n_mouse}</div>
            <div class="detail">{n_mouse/n_total*100:.1f}% of dataset</div>
        </div>
        <div class="card identity">
            <h3>Avg Sequence Identity</h3>
            <div class="metric">{np.mean([s['sequence_identity'] for s in identities.values()])*100:.1f}%</div>
            <div class="detail">Human-Mouse</div>
        </div>
        <div class="card">
            <h3>Overlapping Positions</h3>
            <div class="metric">{len(overlaps_df)}</div>
            <div class="detail">Both species mutated</div>
        </div>
        <div class="card">
            <h3>Conserved Sites</h3>
            <div class="metric">{n_conserved}</div>
            <div class="detail">{n_conserved/(n_conserved+n_not_conserved)*100:.1f}% of mutations</div>
        </div>
    </div>
    
    <!-- Key Findings -->
    <section>
        <h2>🔑 Key Findings for Cross-Species Transfer Learning</h2>
        
        <div class="key-finding">
            <h4>1. Severe Species Imbalance</h4>
            <p>The dataset is heavily skewed toward mouse data ({n_mouse/n_total*100:.1f}%). 
            This imbalance means models trained on mixed data will be dominated by mouse patterns.
            However, if human and mouse share similar mutation-effect relationships at conserved positions,
            mouse data can augment the limited human data effectively.</p>
        </div>
        
        <div class="key-finding">
            <h4>2. High Sequence Conservation</h4>
            <p>Human and mouse ENaC subunits share high sequence identity:
            <ul>
                {''.join([f"<li><strong>{s.capitalize()}</strong>: {identities[s]['sequence_identity']*100:.1f}%</li>" for s in SUBUNITS if s in identities])}
            </ul>
            This suggests mutations at equivalent positions may have similar functional effects.</p>
        </div>
        
        <div class="key-finding">
            <h4>3. Position Mapping Success</h4>
            <p><strong>{n_maps_to_position}</strong> mutations ({n_maps_to_position/n_total*100:.1f}%) map to an equivalent position in the other species.
            The remaining mutations occur at positions that align to gaps (insertions/deletions between species).</p>
        </div>
        
        <div class="key-finding">
            <h4>4. Conservation at Mutation Sites</h4>
            <p>Of mutations at mappable positions, <strong>{n_conserved}</strong> ({n_conserved/(n_conserved+n_not_conserved)*100:.1f}%) 
            occur at positions where the wildtype amino acid is identical between human and mouse.
            These are the most informative for cross-species transfer.</p>
        </div>
        
        <div class="implication">
            <h4>💡 Implication for ML Models</h4>
            <p>Features that capture <strong>position-relative properties</strong> (aligned position, conservation scores, 
            domain location) should transfer well between species. Features that depend on <strong>absolute sequence position</strong>
            may not transfer as effectively due to insertions/deletions between species.</p>
        </div>
    </section>
    
    <!-- Species Distribution -->
    <section>
        <h2>📊 Mutation Distribution by Species</h2>
        <div class="plot-container">
            <img src="{species_dist_plot}" alt="Species Distribution">
        </div>
    </section>
    
    <!-- Position Distribution -->
    <section>
        <h2>📍 Mutation Position Distribution</h2>
        <div class="plot-container">
            <img src="{position_dist_plot}" alt="Position Distribution">
        </div>
        <p>Human mutations tend to cluster at specific positions (functional hotspots), 
        while mouse mutations often come from systematic scanning studies with broader coverage.</p>
    </section>
    
    <!-- Conservation Analysis -->
    <section>
        <h2>🔬 Conservation Analysis</h2>
        <div class="plot-container">
            <img src="{conservation_plot}" alt="Conservation Analysis">
        </div>
    </section>
    
    <!-- Aligned Position Heatmaps -->
    <section>
        <h2>🗺️ Mutation Density Along Aligned Sequence</h2>
        {''.join([f'<h3>{subunit.capitalize()} Subunit</h3><div class="plot-container"><img src="{heatmap_plots[subunit]}" alt="{subunit} heatmap"></div>' for subunit in SUBUNITS])}
    </section>
    
    <!-- Overlapping Positions -->
    <section>
        <h2>🔗 Overlapping Mutation Positions</h2>
        <p>These positions have mutations in <strong>both</strong> human and mouse. 
        They are particularly valuable for understanding cross-species conservation of mutation effects.</p>
        
        <div class="plot-container">
            <img src="{overlaps_plot}" alt="Overlapping Positions Analysis">
        </div>
        
        <h3>Detailed Overlapping Positions Table</h3>
        <table id="overlapsTable">
            <thead>
                <tr>
                    <th onclick="sortTable('overlapsTable', 0)">Subunit ↕</th>
                    <th onclick="sortTable('overlapsTable', 1)">Aligned Pos ↕</th>
                    <th onclick="sortTable('overlapsTable', 2)">Human Pos ↕</th>
                    <th onclick="sortTable('overlapsTable', 3)">Mouse Pos ↕</th>
                    <th onclick="sortTable('overlapsTable', 4)">Human WT ↕</th>
                    <th onclick="sortTable('overlapsTable', 5)">Mouse WT ↕</th>
                    <th onclick="sortTable('overlapsTable', 6)">Conserved ↕</th>
                    <th onclick="sortTable('overlapsTable', 7)">Human Effects ↕</th>
                    <th onclick="sortTable('overlapsTable', 8)">Mouse Effects ↕</th>
                    <th onclick="sortTable('overlapsTable', 9)">Match ↕</th>
                </tr>
            </thead>
            <tbody>
                {overlaps_table_rows}
            </tbody>
        </table>
    </section>
    
    <!-- Sequence Identity Details -->
    <section>
        <h2>📐 Sequence Identity Details</h2>
        <table>
            <thead>
                <tr>
                    <th>Subunit</th>
                    <th>Human Length</th>
                    <th>Mouse Length</th>
                    <th>Aligned Positions</th>
                    <th>Identical Positions</th>
                    <th>Sequence Identity</th>
                </tr>
            </thead>
            <tbody>
                {''.join([f"""
                <tr>
                    <td>{s.capitalize()}</td>
                    <td>{identities[s]['human_length']}</td>
                    <td>{identities[s]['mouse_length']}</td>
                    <td>{identities[s]['aligned_positions']}</td>
                    <td>{identities[s]['identical_positions']}</td>
                    <td><strong>{identities[s]['sequence_identity']*100:.1f}%</strong></td>
                </tr>
                """ for s in SUBUNITS if s in identities])}
            </tbody>
        </table>
    </section>
    
    <!-- Recommendations -->
    <section>
        <h2>💡 Recommendations for Species Transfer Experiments</h2>
        
        <div class="implication">
            <h4>1. Use Aligned Position Features</h4>
            <p>Instead of raw sequence position, use the <strong>MSA-aligned position</strong> as a feature.
            This allows the model to recognize equivalent positions across species.</p>
        </div>
        
        <div class="implication">
            <h4>2. Weight by Conservation</h4>
            <p>Consider giving higher weight to mutations at <strong>conserved positions</strong> 
            (same wildtype AA in both species) during training, as these are most likely to have 
            transferable effect patterns.</p>
        </div>
        
        <div class="implication">
            <h4>3. Domain-Aware Features</h4>
            <p>ENaC domains (transmembrane, extracellular loop, intracellular) are functionally 
            conserved. Features that encode domain membership should transfer well.</p>
        </div>
        
        <div class="implication">
            <h4>4. Subunit-Specific Analysis</h4>
            <p>The gamma subunit has very different coverage between species (few human, many mouse).
            Consider subunit-specific models or careful handling of this imbalance.</p>
        </div>
    </section>
    
    <!-- Glossary -->
    <section>
        <h2>📖 Quick Reference Glossary</h2>
        <table>
            <thead>
                <tr>
                    <th style="width: 25%;">Term</th>
                    <th>Definition</th>
                    <th style="width: 30%;">ML Analogy</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Amino Acid (AA)</strong></td>
                    <td>Building block of proteins. 20 types, each with a 1-letter code (A-Y).</td>
                    <td>Token in a vocabulary of size 20</td>
                </tr>
                <tr>
                    <td><strong>Sequence</strong></td>
                    <td>Chain of amino acids that forms a protein. E.g., "MGSVR..."</td>
                    <td>1D input tensor of categorical tokens</td>
                </tr>
                <tr>
                    <td><strong>Position</strong></td>
                    <td>Location of an amino acid in the sequence (1-indexed).</td>
                    <td>Token index in sequence</td>
                </tr>
                <tr>
                    <td><strong>Wildtype (WT)</strong></td>
                    <td>The "normal" reference sequence before any mutation.</td>
                    <td>Original input before perturbation</td>
                </tr>
                <tr>
                    <td><strong>Mutation</strong></td>
                    <td>Change of one amino acid to another (e.g., R→K at position 100).</td>
                    <td>Token replacement in sequence</td>
                </tr>
                <tr>
                    <td><strong>Subunit</strong></td>
                    <td>One protein chain in a multi-chain complex. ENaC has α, β, γ.</td>
                    <td>Different feature groups or modalities</td>
                </tr>
                <tr>
                    <td><strong>MSA (Multiple Sequence Alignment)</strong></td>
                    <td>Alignment of sequences from different species to find equivalent positions.</td>
                    <td>Tokenization with padding for variable-length inputs</td>
                </tr>
                <tr>
                    <td><strong>Gap (-)</strong></td>
                    <td>Placeholder for an insertion/deletion during evolution.</td>
                    <td>Padding token</td>
                </tr>
                <tr>
                    <td><strong>Aligned Position</strong></td>
                    <td>Column number in the alignment (same across species).</td>
                    <td>Normalized position feature</td>
                </tr>
                <tr>
                    <td><strong>Conservation</strong></td>
                    <td>Same amino acid at an aligned position across species.</td>
                    <td>Feature stability across domains</td>
                </tr>
                <tr>
                    <td><strong>Sequence Identity</strong></td>
                    <td>Percentage of positions with the same amino acid in both species.</td>
                    <td>Similarity metric between datasets</td>
                </tr>
                <tr>
                    <td><strong>Gain-of-Function</strong></td>
                    <td>Mutation that increases channel activity (→ hypertension).</td>
                    <td>Class label = 2</td>
                </tr>
                <tr>
                    <td><strong>Loss-of-Function</strong></td>
                    <td>Mutation that decreases channel activity (→ hypotension).</td>
                    <td>Class label = 0</td>
                </tr>
                <tr>
                    <td><strong>No-Net-Effect</strong></td>
                    <td>Mutation with no significant functional impact.</td>
                    <td>Class label = 1</td>
                </tr>
            </tbody>
        </table>
    </section>
    
    <footer>
        <p>Generated by VEP Species Comparison Analysis</p>
        <p>Data: {n_total} mutations | MSA: Clustal Omega alignment</p>
    </footer>
    
    <script>
        function sortTable(tableId, columnIndex) {{
            const table = document.getElementById(tableId);
            const tbody = table.querySelector('tbody');
            const rows = Array.from(tbody.rows);
            
            const isNumeric = !isNaN(parseFloat(rows[0]?.cells[columnIndex]?.textContent));
            
            rows.sort((a, b) => {{
                let aVal = a.cells[columnIndex].textContent.trim();
                let bVal = b.cells[columnIndex].textContent.trim();
                
                if (isNumeric) {{
                    aVal = parseFloat(aVal) || 0;
                    bVal = parseFloat(bVal) || 0;
                    return aVal - bVal;
                }}
                return aVal.localeCompare(bVal);
            }});
            
            // Check if already sorted ascending
            const currentOrder = table.dataset.sortOrder || 'none';
            const currentCol = table.dataset.sortCol;
            
            if (currentCol == columnIndex && currentOrder === 'asc') {{
                rows.reverse();
                table.dataset.sortOrder = 'desc';
            }} else {{
                table.dataset.sortOrder = 'asc';
            }}
            table.dataset.sortCol = columnIndex;
            
            rows.forEach(row => tbody.appendChild(row));
        }}
    </script>
</body>
</html>
    """
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"✅ Report generated: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate species comparison report for ENaC mutations'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='data/processed/cleaned_mutations_nodup.csv',
        help='Path to mutation data CSV',
    )
    parser.add_argument(
        '--msa',
        type=str,
        default='data/processed/wildtype_msa.fasta',
        help='Path to MSA FASTA file',
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/species_comparison_report.html',
        help='Output HTML report path',
    )
    
    args = parser.parse_args()
    
    # Resolve paths relative to project root
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / args.data
    msa_path = project_root / args.msa
    output_path = project_root / args.output
    
    print("=" * 70)
    print("ENaC SPECIES COMPARISON ANALYSIS")
    print("=" * 70)
    print(f"Data:   {data_path}")
    print(f"MSA:    {msa_path}")
    print(f"Output: {output_path}")
    print("=" * 70)
    
    # Load MSA and build position maps
    print("\n📖 Loading MSA alignment...")
    msa_dict = load_msa(msa_path)
    print(f"   Loaded {len(msa_dict)} sequences")
    
    print("\n🗺️  Building position mappings...")
    position_maps = build_species_position_maps(msa_dict)
    
    for species in SPECIES:
        for subunit in SUBUNITS:
            if subunit in position_maps.get(species, {}):
                seq_len = len(position_maps[species][subunit]['sequence'])
                print(f"   {species.capitalize()} {subunit}: {seq_len} residues")
    
    # Load mutation data
    print("\n📊 Loading mutation data...")
    df = load_mutation_data(data_path)
    print(f"   Loaded {len(df)} mutations")
    
    # Analyze aligned positions
    print("\n🔬 Analyzing aligned positions...")
    df_aligned = analyze_aligned_positions(df, position_maps)
    
    # Find overlapping positions
    print("\n🔗 Finding overlapping positions...")
    overlaps_df = find_overlapping_positions(df_aligned)
    print(f"   Found {len(overlaps_df)} positions with mutations in both species")
    
    # Generate report
    print("\n📝 Generating HTML report...")
    generate_html_report(df, df_aligned, overlaps_df, position_maps, output_path)
    
    print("\n" + "=" * 70)
    print("DONE!")
    print("=" * 70)


if __name__ == '__main__':
    main()
