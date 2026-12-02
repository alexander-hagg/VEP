#!/usr/bin/env python
"""
Duplicate-removal audit for the ENaC mutation dataset.

Outputs a CSV with every row from the cleaned dataset, tagged with:
  - removed_exact_dup      : True if dropped because the full row
                             (mutation identity + effect) already appeared earlier
  - removed_conflict_dup   : True if dropped because the same mutation identity
                             appeared with a DIFFERENT effect in an earlier row
  - kept                   : True if this row survives into cleaned_mutations_nodup.csv

Also prints summary statistics and percentages.

Run from the repository root with the `vep` conda environment active:
    python scripts/analyze_duplicates.py
"""

import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_FILE = DATA_DIR / "provenance" / "mutant_data.csv"
OUT_FILE = DATA_DIR / "processed" / "duplicate_audit.csv"

sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Load & initial cleaning (mirrors clean_mutation_data, pre-dedup steps only)
# ---------------------------------------------------------------------------
raw = pd.read_csv(RAW_FILE, sep=";", dtype=str)

# Rename columns to standard names
col_map = {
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
}
df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})

# --- Drop missing essentials ---
essential = ['species', 'protein_subunit', 'mutation_position', 'wildtype_aa', 'effect']
df = df.dropna(subset=essential)

# --- Keep only single-position substitutions ---
def is_valid_position(pos):
    try:
        int(str(pos).strip())
        return True
    except (ValueError, TypeError):
        return False

df = df[df['mutation_position'].apply(is_valid_position)].copy()
df['mutation_position'] = df['mutation_position'].astype(int)

if 'modification_type' in df.columns:
    df = df[df['modification_type'].str.lower() == 'substitution'].copy()

# --- Standardise AA codes ---
for col in ['wildtype_aa', 'variant_aa']:
    df[col] = df[col].str.upper().str.strip()

valid_aa = set('ACDEFGHIKLMNPQRSTVWY')

def is_valid_aa(aa):
    if pd.isna(aa):
        return False
    return len(str(aa).strip()) == 1 and str(aa).strip().upper() in valid_aa

df = df[df['wildtype_aa'].apply(is_valid_aa) & df['variant_aa'].apply(is_valid_aa)].copy()
df = df.reset_index(drop=True)

n_cleaned = len(df)

# ---------------------------------------------------------------------------
# Tag duplicates
# ---------------------------------------------------------------------------
# Define mutation-identity key (the 5-tuple used for dedup)
ID_COLS = ['species', 'protein_subunit', 'mutation_position', 'wildtype_aa', 'variant_aa']
# Full key including effect (used for exact-dup detection)
FULL_COLS = ID_COLS + ['effect']

# Step 1: mark exact duplicates (same 5-tuple + same effect, not the first occurrence)
df['_is_exact_dup'] = df.duplicated(subset=FULL_COLS, keep='first')

# Step 2: after removing exact dups, identify conflicting rows
#   i.e. same 5-tuple but different effect from the first surviving entry
df_no_exact = df[~df['_is_exact_dup']].copy()
df['_is_conflict_dup'] = (
    ~df['_is_exact_dup']                                        # survived exact-dup pass
    & df.duplicated(subset=ID_COLS, keep='first')               # but 5-tuple already seen
)

# Step 3: the kept set = not exact dup AND not conflict dup
df['kept'] = ~df['_is_exact_dup'] & ~df['_is_conflict_dup']

# Rename for output clarity
df = df.rename(columns={
    '_is_exact_dup': 'removed_exact_dup',
    '_is_conflict_dup': 'removed_conflict_dup',
})

# ---------------------------------------------------------------------------
# Select and order output columns
# ---------------------------------------------------------------------------
# Core mutation info + paper-lookup columns + audit flags
output_cols = [
    # Mutation identity
    'species', 'protein_subunit', 'mutation_position', 'wildtype_aa', 'variant_aa', 'effect',
    # Paper lookup info
    'pmid', 'oid', 'measuring_technique', 'pathology', 'entry_by', 'is_correct',
    # Modification type for reference
    'modification_type',
    # Audit flags
    'kept', 'removed_exact_dup', 'removed_conflict_dup',
]
output_cols = [c for c in output_cols if c in df.columns]
out = df[output_cols].copy()

# Sort: conflicting cases first, then exact dups, then kept — all sorted by mutation identity
out['_sort_key'] = (
    out['removed_conflict_dup'].astype(int) * 2
    + out['removed_exact_dup'].astype(int)
)
out = out.sort_values(
    by=['species', 'protein_subunit', 'mutation_position', 'wildtype_aa', 'variant_aa', '_sort_key'],
    ascending=[True, True, True, True, True, False]
).drop(columns='_sort_key').reset_index(drop=True)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_FILE, index=False, sep=";")
print(f"Saved audit CSV to: {OUT_FILE}")

# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------
n_raw = len(raw)
n_exact_dup = df['removed_exact_dup'].sum()
n_conflict_dup = df['removed_conflict_dup'].sum()
n_kept = df['kept'].sum()

print()
print("=" * 60)
print("DUPLICATE AUDIT SUMMARY")
print("=" * 60)
print(f"  Raw entries (original CSV):               {n_raw:>6}")
print(f"  After initial cleaning (pre-dedup):       {n_cleaned:>6}")
print()
print(f"  Removed — exact duplicates:               {n_exact_dup:>6}")
print(f"    (same mutation identity + same effect)")
print(f"  Removed — conflicting duplicates:         {n_conflict_dup:>6}")
print(f"    (same mutation identity, diff. effect)")
print(f"  Kept (final dataset):                     {n_kept:>6}")
print()
print(f"  Conflicting dups as % of cleaned dataset: "
      f"{100 * n_conflict_dup / n_cleaned:.1f}%  ({n_conflict_dup}/{n_cleaned})")
print(f"  Conflicting dups as % of raw dataset:     "
      f"{100 * n_conflict_dup / n_raw:.1f}%  ({n_conflict_dup}/{n_raw})")
print("=" * 60)

# ---------------------------------------------------------------------------
# Show the conflicting cases (most useful for manual review)
# ---------------------------------------------------------------------------
conflicts = out[out['removed_conflict_dup']].copy()
if len(conflicts) > 0:
    print(f"\nConflicting annotation cases ({len(conflicts)} rows discarded):")
    print("-" * 60)
    # For each conflicting row, also show the row that was kept
    conflict_ids = conflicts[ID_COLS].drop_duplicates()
    for _, mut in conflict_ids.iterrows():
        mask = (
            (out['species'] == mut['species']) &
            (out['protein_subunit'] == mut['protein_subunit']) &
            (out['mutation_position'] == mut['mutation_position']) &
            (out['wildtype_aa'] == mut['wildtype_aa']) &
            (out['variant_aa'] == mut['variant_aa'])
        )
        group = out[mask][['species', 'protein_subunit', 'mutation_position',
                            'wildtype_aa', 'variant_aa', 'effect',
                            'pmid', 'measuring_technique',
                            'kept', 'removed_conflict_dup']].to_string(index=False)
        print(group)
        print()
else:
    print("\nNo conflicting annotation cases found.")

# ---------------------------------------------------------------------------
# Export conflicting_annotations.csv
# Includes all rows belonging to mutation identities with at least one
# conflicting duplicate, but excludes exact duplicates.
# ---------------------------------------------------------------------------
CONFLICT_OUT_FILE = DATA_DIR / "provenance" / "conflicting_annotations.csv"

conflict_ids = out[out['removed_conflict_dup']][ID_COLS].drop_duplicates()
# All rows for those identities, excluding exact duplicates
conflicts_full = out[~out['removed_exact_dup']].merge(conflict_ids, on=ID_COLS, how='inner')
conflicts_full = conflicts_full.sort_values(
    by=ID_COLS + ['kept'],
    ascending=[True, True, True, True, True, False]
).reset_index(drop=True)

conflicts_full.to_csv(CONFLICT_OUT_FILE, index=False, sep=";")
print(f"\nSaved conflicting annotations to: {CONFLICT_OUT_FILE}")
print(f"  Unique conflicting mutation identities: {len(conflict_ids)}")
print(f"  Total rows (excl. exact dups):          {len(conflicts_full)}")
print(f"    - kept:             {int(conflicts_full['kept'].sum())}")
print(f"    - removed_conflict: {int(conflicts_full['removed_conflict_dup'].sum())}")

# ---------------------------------------------------------------------------
# Export cleaned_mutations_noconflict.csv
# Start from cleaned_nodup (the dataset used in all experiments), then
# remove every mutation identity that appears in any conflicting annotation.
# Result: a fully irresolvable-annotation-free dataset.
# ---------------------------------------------------------------------------
NOCONFLICT_OUT_FILE = DATA_DIR / "processed" / "cleaned_mutations_noconflict.csv"

# cleaned_mutations_nodup.csv is not shipped with the repository (it is a legacy
# v2 input, regenerable from the provenance file). Rebuild it if it is absent.
_nodup_path = DATA_DIR / "processed" / "cleaned_mutations_nodup.csv"
if _nodup_path.exists():
    nodup = pd.read_csv(_nodup_path, sep=";")
else:
    from vep.data.loader import clean_mutation_data, load_mutation_data
    nodup = clean_mutation_data(
        load_mutation_data(source="original"), remove_duplicate_mutations=True
    )
    nodup.to_csv(_nodup_path, index=False, sep=";")
    print(f"Generated {_nodup_path} from data/provenance/mutant_data.csv")
# Left-join nodup against conflict identities; keep only rows with no match
noconflict = nodup.merge(conflict_ids, on=ID_COLS, how="left", indicator=True)
noconflict = (
    noconflict[noconflict["_merge"] == "left_only"]
    .drop(columns="_merge")
    .reset_index(drop=True)
)
noconflict.to_csv(NOCONFLICT_OUT_FILE, index=False, sep=";")

n_removed_nc = len(nodup) - len(noconflict)
print(f"\nSaved conflict-free dataset to: {NOCONFLICT_OUT_FILE}")
print(f"  cleaned_nodup rows:           {len(nodup)}")
print(f"  Conflict identities removed:  {n_removed_nc}  ({len(conflict_ids)} unique mutations)")
print(f"  cleaned_noconflict rows:      {len(noconflict)}")
