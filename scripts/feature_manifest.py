"""Fingerprint the feature definitions the experiments use.

The feature pipeline can drift without any visible symptom. The AA-property
table is read from the ``aaindex`` package, BLOSUM62 from Biopython, the
structural columns from whatever mmCIF the loader finds for the template, and
the combined encoding from a hand-maintained list of duplicate columns to drop.
A change in any of them shifts every number in the paper while shapes, NaN
checks and unit tests stay green.

``data/feature_manifest.json`` records, for each encoding, the ordered column
names and a digest of the feature matrix built from the 296 curated variants.
``--check`` recomputes both and fails on any difference.

Usage:
    python scripts/feature_manifest.py --check    # verify against the manifest
    python scripts/feature_manifest.py --write    # regenerate it (only after a
                                                  # deliberate definition change)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "data" / "feature_manifest.json"

# What the manuscript reports for the feature encoding (Methods, ablation).
PAPER = {
    "encoding": "combined",
    "n_features": 50,
    "groups": {"physicochemical": 33, "structural": 8, "sequential_evolutionary": 9},
}

# Rounding used before hashing: definitions, not float noise, must move the digest.
ROUND = 6


def _digest(matrix) -> str:
    array = np.asarray(matrix, dtype=float)
    rounded = np.round(array, ROUND)
    h = hashlib.sha256()
    h.update(str(array.shape).encode())
    h.update(np.ascontiguousarray(rounded).tobytes())
    return h.hexdigest()


def _names_digest(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def build() -> dict:
    """Recompute the manifest from the current code and data."""
    import aaindex
    import Bio

    from vep.config import PDB_ID
    from vep.data.loader import load_mutation_data
    from vep.training.runner import _build_feature_groups, _encode_features

    df = load_mutation_data(source="curated")

    encodings = {}
    for name in ("ordinal", "onehot", "fullseq", "combined"):
        X, _y, feature_names = _encode_features(df, name)
        encodings[name] = {
            "n_rows": int(np.asarray(X).shape[0]),
            "n_features": int(np.asarray(X).shape[1]),
            "names_sha256": _names_digest([str(n) for n in feature_names]),
            "values_sha256": _digest(X),
        }

    # The ablation partitions the combined encoding into three groups; the paper
    # quotes the same three counts, so a partition change must fail here too.
    _X, _y, combined_names = _encode_features(df, "combined")
    groups = _build_feature_groups(combined_names)
    group_counts = {k: len(v) for k, v in groups.items()}
    if sum(group_counts.values()) != len(combined_names):
        raise SystemExit(
            f"feature groups cover {sum(group_counts.values())} of {len(combined_names)} columns"
        )
    encodings["combined"]["groups"] = group_counts

    return {
        "template": PDB_ID,
        "paper": PAPER,
        "encodings": encodings,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "aaindex": getattr(aaindex, "__version__", "unknown"),
            "biopython": getattr(Bio, "__version__", "unknown"),
        },
    }


def check() -> int:
    """Compare the live features against the committed manifest."""
    if not MANIFEST.exists():
        print(f"missing manifest: {MANIFEST}")
        return 1

    expected = json.loads(MANIFEST.read_text())
    live = build()
    failures = []
    if expected.get("template") != live.get("template"):
        failures.append(
            f"template: manifest is for {expected.get('template')}, "
            f"PDB_ID is {live.get('template')} (structural features differ per template)"
        )

    for name, want in expected["encodings"].items():
        got = live["encodings"].get(name)
        if got is None:
            failures.append(f"{name}: encoding disappeared")
            continue
        for field in ("n_rows", "n_features", "names_sha256", "values_sha256", "groups"):
            if field in want and want[field] != got.get(field):
                failures.append(f"{name}.{field}: manifest {want[field]!r}, live {got.get(field)!r}")

    combined = live["encodings"]["combined"]
    if combined["n_features"] != PAPER["n_features"]:
        failures.append(
            f"combined has {combined['n_features']} features, the paper reports {PAPER['n_features']}"
        )
    if combined["groups"] != PAPER["groups"]:
        failures.append(f"groups are {combined['groups']}, the paper reports {PAPER['groups']}")

    if failures:
        print("feature definitions differ from the manifest:")
        for f in failures:
            print(f"  FAIL {f}")
        print("\nIf the change is deliberate, regenerate with --write and update the paper.")
        return 1

    n = combined["n_features"]
    print(f"feature definitions match the manifest ({n} features: {combined['groups']})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="regenerate the manifest")
    ap.add_argument("--check", action="store_true", help="verify against the manifest (default)")
    args = ap.parse_args()

    if args.write:
        manifest = build()
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"wrote {MANIFEST.relative_to(ROOT)}")
        return 0
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
