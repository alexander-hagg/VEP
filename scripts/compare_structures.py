#!/usr/bin/env python
"""
Compare ALL feature encodings produced with 6BQN vs 6WTH.

For each encoding strategy, fit the encoder on the full mutation dataset
using each PDB structure, then compare the resulting feature matrices.

Only the domain-driven encodings (engineered, engineered_original,
combined) load the PDB — sequence-based encodings (ordinal, onehot,
fullseq) are independent of the structure and serve as a sanity check.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

import vep.features.noah_features.config as cfg
from vep.data.loader import load_mutation_data, load_wildtype_sequences
from vep.data.encoders import get_encoder
from vep.features.engineered import EngineeredFeatureEncoder
from vep.features.noah_original import NoahOriginalFeatureEncoder, CombinedFeatureEncoder


# ── Encoder factory ─────────────────────────────────────────────────────────
def make_encoder(name: str):
    """Create an encoder by name."""
    if name == "engineered":
        return EngineeredFeatureEncoder()
    elif name == "engineered_original":
        return NoahOriginalFeatureEncoder()
    elif name == "combined":
        return CombinedFeatureEncoder()
    else:
        return get_encoder(name, scale=False)


# ── Load data once ──────────────────────────────────────────────────────────
df = load_mutation_data(source="cleaned_nodup")
wt = load_wildtype_sequences()
print(f"Variants: {len(df)}")

# ── Encodings to compare ────────────────────────────────────────────────────
encoding_names = [
    "ordinal",
    "onehot",
    "fullseq",
    "combined",
]

# ── PDB structures to compare ───────────────────────────────────────────────
pdb_ids = ["6BQN", "6WTH", "6WTH_6BQN"]

# ── Extract features under each PDB_ID ──────────────────────────────────────
results: dict[str, dict[str, np.ndarray]] = {}
for pdb_id in pdb_ids:
    cfg.PDB_ID = pdb_id
    results[pdb_id] = {}
    for name in encoding_names:
        enc = make_encoder(name)
        if name in ("ordinal", "onehot", "fullseq"):
            X = enc.fit_transform(df, wildtype_sequences=wt)
        else:
            X = enc.fit_transform(df)
        results[pdb_id][name] = X

# ── Compare all pairs ───────────────────────────────────────────────────────
print(f"\n{'='*85}")
header = f"{'Encoding':<20}"
for p2 in pdb_ids:
    header += f"  vs {p2:<12}"
header += f"  {'Features':>8}"
print(header)
print(f"{'='*85}")

X_ref = results["6BQN"]
for name in encoding_names:
    n_feats = X_ref[name].shape[1]
    row = f"{name:<20}"
    for p2 in pdb_ids:
        X2 = results[p2][name]
        if np.array_equal(X_ref[name], X2):
            row += f"  {'✅':<14}"
        else:
            diff = X_ref[name].astype(float) - X2.astype(float)
            n_diff = np.count_nonzero(~np.isclose(X_ref[name], X2, atol=1e-10))
            max_abs = np.abs(diff).max()
            row += f"  {n_diff:>4}d/{max_abs:>7.1e}  "
    row += f"  {n_feats:>8}"
    print(row)

# ── Drill-down if any domain-driven encoding differs ──────────────────────
differing = []
for n in ["combined"]:
    for i in range(1, len(pdb_ids)):
        if not np.array_equal(results[pdb_ids[0]][n], results[pdb_ids[i]][n]):
            differing.append(n)
            break

if differing:
    print(f"\n{'='*85}")
    print("Feature-level breakdown for domain-driven encodings")
    print(f"{'='*85}")

    for name in ["combined"]:
        if name not in differing:
            continue
        X_ref = results[pdb_ids[0]][name].astype(float)
        X_alt = results[pdb_ids[1]][name].astype(float)

        enc = make_encoder(name)
        enc.fit_transform(df)
        fnames = enc.get_feature_names_out()

        print(f"\n  ── {name} ({len(fnames)} features) ──")
        for i, fname in enumerate(fnames):
            col_ref = X_ref[:, i]
            col_alt = X_alt[:, i]
            if not np.allclose(col_ref, col_alt, atol=1e-10):
                diff = np.abs(col_ref - col_alt)
                max_pos = np.argmax(diff)
                print(f"    ❌ {fname:40s} max |Δ| = {diff.max():.6e}  "
                      f"(at row {max_pos}: {col_ref[max_pos]:.4f} vs {col_alt[max_pos]:.4f})")
        else:
            print(f"    {name}: all features are identical ✅")

# ── Summary ─────────────────────────────────────────────────────────────────
print(f"\n{'='*85}")
all_same = all(
    np.array_equal(results[pdb_ids[0]][n], results[pdb_ids[i]][n])
    for n in encoding_names
    for i in range(1, len(pdb_ids))
)
if all_same:
    print(f"✅ ALL ENCODINGS are identical across all {len(pdb_ids)} structures.")
else:
    print(f"⚠ Differences found in some encodings between structures (details above).")
print(f"{'='*85}")
