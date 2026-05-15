#!/usr/bin/env python
"""
Sanity check: verify that PDB 6WTH (replacement for 6BQN) loads correctly
and produces valid structural features for a handful of test variants.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from vep.config import PDB_ID
from vep.features.noah_features.structural_features import (
    load_data_resources,
    build_wildtype_to_structure_maps,
    get_ss_from_struct,
    get_ss_from_dssp,
    get_rsa,
    get_cbeta_density,
    get_b_factor,
    get_is_unmappable,
)
from vep.features.noah_features.position_features import load_uniprot_sequences

print(f"🔍 Checking PDB_ID = {PDB_ID}")

# Expected chain mapping
expected_chains = {"alpha": "A", "beta": "B", "gamma": "C"}

# ── 1. Load structure resources ────────────────────────────────────────────
print("\n1️⃣  Loading structure resources...")
try:
    resources = load_data_resources()
    print("   ✅ Structure resources loaded successfully")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    sys.exit(1)

# Check loaded structure
structure = resources["structure"]
model = structure[0]
chains = {c.get_id() for c in model.get_chains()}
print(f"   Model chains present: {sorted(chains)}")
for subunit, expected_chain in expected_chains.items():
    if expected_chain in chains:
        print(f"   ✅ Subunit {subunit} → chain {expected_chain} found")
    else:
        print(f"   ❌ Subunit {subunit} → chain {expected_chain} MISSING!")

# DSSP
if "dssp_dict" in resources:
    print(f"   ✅ DSSP dict loaded ({len(resources['dssp_dict'])} residues)")
else:
    print("   ❌ DSSP dict missing")

# ── 2. Build alignment maps ────────────────────────────────────────────────
print("\n2️⃣  Building wildtype-to-structure alignment maps...")
uniprot_seqs = load_uniprot_sequences()
master_maps = build_wildtype_to_structure_maps(uniprot_seqs, structure)
print(f"   ✅ Maps built for {len(master_maps)} species/subunit combos")
for key, mapping in master_maps.items():
    mapped = sum(1 for v in mapping.values() if v is not None)
    total = len(mapping)
    print(f"      {key}: {mapped}/{total} residues mapped to structure")

# ── 3. Extract features for a few test variants ────────────────────────────
print("\n3️⃣  Extracting structural features for test variants...")

test_variants = pd.DataFrame([
    # (species, subunit, position, wt, mut)
    ("human", "alpha", 100, "S", "L"),   # should be mappable
    ("human", "beta",  50, "V", "M"),    # should be mappable
    ("human", "gamma", 200, "T", "A"),   # should be mappable
    ("mouse", "alpha", 100, "S", "L"),   # mouse, mapped via alignment
    ("mouse", "beta",  50, "V", "M"),
    ("mouse", "gamma", 200, "T", "A"),
], columns=["species", "protein_subunit", "mutation_position", "wildtype_aa", "variant_aa"])

features = pd.DataFrame(index=test_variants.index)
features["ss_mmcif"] = get_ss_from_struct(test_variants, master_maps, resources["mmcif_ss_dict"]["structure"])
features["ss_dssp"]   = get_ss_from_dssp(test_variants, master_maps, resources["dssp_dict"])
features["rsa"]       = get_rsa(test_variants, master_maps, resources["dssp_dict"], resources["max_asa_scale"])
features["cbeta_density"] = get_cbeta_density(test_variants, master_maps, structure)
features["b_factor"]  = get_b_factor(test_variants, master_maps, structure)
features["is_unmappable"] = get_is_unmappable(test_variants, master_maps)

# Merge and display
result = pd.concat([test_variants[["species", "protein_subunit", "mutation_position", "wildtype_aa", "variant_aa"]], features], axis=1)
print(result.to_string(index=False))

# ── 4. Quick validation ────────────────────────────────────────────────────
print("\n4️⃣  Validating feature plausibility...")

all_ok = True

# RSA should be in [0, 1] for mapped positions
mapped_rows = result[result["is_unmappable"] == 0]
if len(mapped_rows) > 0:
    rsa_ok = mapped_rows["rsa"].between(0, 1.1).all()
    print(f"   ✅ RSA in [0, 1.1] for mapped: {rsa_ok}" if rsa_ok else f"   ❌ RSA out of range: {mapped_rows['rsa'].values}")
    all_ok &= rsa_ok

# B-factor should be >= 0 for mapped positions
bf_ok = (mapped_rows["b_factor"] >= 0).all()
print(f"   ✅ B-factor >= 0 for mapped: {bf_ok}" if bf_ok else f"   ❌ B-factor negative: {mapped_rows['b_factor'].values}")
all_ok &= bf_ok

# DSSP should be non-null for mapped positions
dssp_ok = mapped_rows["ss_dssp"].notna().all()
print(f"   ✅ DSSP non-null for mapped: {dssp_ok}" if dssp_ok else f"   ❌ DSSP null for mapped")
all_ok &= dssp_ok

# Cβ density should be >= 0
cbeta_ok = (mapped_rows["cbeta_density"] >= 0).all()
print(f"   ✅ Cβ density >= 0: {cbeta_ok}" if cbeta_ok else f"   ❌ Cβ density negative")
all_ok &= cbeta_ok

# Unmappable should be 0 or 1
um_ok = result["is_unmappable"].isin([0, 1]).all()
print(f"   ✅ is_unmappable is binary: {um_ok}" if um_ok else f"   ❌ is_unmappable not binary")
all_ok &= um_ok

# ── 5. Summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
if all_ok:
    print("✅  ALL CHECKS PASSED — 6WTH is working correctly!")
else:
    print("❌  SOME CHECKS FAILED — review output above")
print("=" * 55)