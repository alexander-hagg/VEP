#!/usr/bin/env python
"""Verify that the shipped data reproduces the numbers reported in the paper.

This is the gate for "the data in this repository is the data the experiments
used". It checks three layers:

1. the curated CSV against the dataset macros in ``paper/tables/stats.tex``;
2. every feature matrix the paper's encodings produce, built from ``data/`` —
   shapes, and the absence of NaN/inf;
3. the provenance chain (raw -> cleaned -> conflicts -> final) against the
   same macros.

Run from the repository root:

    python scripts/verify_data.py            # exit 0 = all checks pass
    python scripts/verify_data.py --features # also build the feature matrices (~2 min)

The feature check is skipped by default because it needs biopython and parses
the three structures; add ``--features`` to include it.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILS: list[str] = []


def check(name: str, got, expected) -> None:
    ok = got == expected
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: got {got!r}, expected {expected!r}")
    if not ok:
        FAILS.append(f"{name}: got {got!r}, expected {expected!r}")


def paper_macros() -> dict[str, str]:
    """Read the auto-generated macros from paper/tables/stats.tex."""
    path = ROOT / "paper" / "tables" / "stats.tex"
    if not path.exists():
        print(f"  [skip] {path} not found")
        return {}
    text = path.read_text()
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))


def int_macro(macros: dict[str, str], key: str) -> int | None:
    raw = macros.get(key)
    if raw is None:
        return None
    m = re.match(r"-?\d+", raw.strip())
    return int(m.group()) if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true", help="also build all feature matrices")
    args = ap.parse_args()

    import pandas as pd

    from vep.config import PROVENANCE_DIR
    from vep.data.loader import CURATED_MUTATION_FILE, load_mutation_data

    macros = paper_macros()

    # ── 1. curated dataset ────────────────────────────────────────────────
    print("curated dataset")
    raw = pd.read_csv(CURATED_MUTATION_FILE)
    check("rows in CSV", len(raw), 306)
    df = load_mutation_data(source="curated", use_flag_filter=True)
    check("rows used (use_flag == Y)", len(df), int_macro(macros, "nTotal") or 296)
    check("human", int((df.species == "human").sum()), int_macro(macros, "nHuman") or 71)
    check("mouse", int((df.species == "mouse").sum()), int_macro(macros, "nMouse") or 225)

    for label, macro in [
        ("gain-of-function", "nGoF"),
        ("loss-of-function", "nLoF"),
        ("no-net-effect", "nNnE"),
    ]:
        check(label, int((df.effect == label).sum()), int_macro(macros, macro) or -1)

    for sub in ("alpha", "beta", "gamma"):
        key = {"alpha": "nAlpha", "beta": "nBeta", "gamma": "nGamma"}[sub]
        check(f"subunit {sub}", int((df.protein_subunit == sub).sum()), int_macro(macros, key) or -1)

    check("distinct PMIDs", int(df.pmid.nunique()), int_macro(macros, "nSources") or 26)
    check("single-position substitutions", set(df.modification_type.unique()), {"substitution"})

    # ── 2. provenance chain ───────────────────────────────────────────────
    print("\nprovenance chain")
    raw_csv = PROVENANCE_DIR / "mutant_data.csv"
    cleaned_csv = PROVENANCE_DIR / "cleaned_mutations.csv"
    conflict_csv = PROVENANCE_DIR / "conflicting_annotations.csv"
    curated_csv = ROOT / "data" / "2026-07-14_VEP_Revised_Data_KL.csv"
    for p in (raw_csv, cleaned_csv, conflict_csv):
        if not p.exists():
            print(f"  [skip] {p.relative_to(ROOT)} missing")
            continue
    if raw_csv.exists():
        n = sum(1 for _ in raw_csv.open()) - 1
        check("raw entries", n, int_macro(macros, "nRaw") or 502)
    if cleaned_csv.exists():
        cdf = pd.read_csv(cleaned_csv, sep=";")
        check("cleaned entries", len(cdf), int_macro(macros, "nCleaned") or 362)
    if curated_csv.exists():
        cur = pd.read_csv(curated_csv)
        use_col = next((c for c in cur.columns if "Use (based on" in c), None)
        if use_col is not None:
            cur = cur[cur[use_col].astype(str).str.strip().str.upper() == "Y"]
        check("analysis-set rows", len(cur), int_macro(macros, "nTotal") or 296)
        # Positions are counted per species: human and mouse numbering frames
        # differ, and this is the grouping the CV splitter uses.
        check(
            "unique positions (species, subunit, position)",
            int(cur.groupby(["Species", "ENaC subunit", "AA position"]).ngroups),
            int_macro(macros, "nUniqPos") or 230,
        )
    if conflict_csv.exists():
        n = sum(1 for _ in conflict_csv.open()) - 1
        check("conflicting records", n, int_macro(macros, "nConflicting") or 76)

    # ── 3. feature matrices ──────────────────────────────────────────────
    if args.features:
        import numpy as np

        from vep.data.encoders import FullSequenceEncoder, OneHotEncoder, OrdinalEncoder
        from vep.data.loader import load_wildtype_sequences
        from vep.features.engineered import EngineeredFeatureEncoder
        from vep.features.noah_original import CombinedFeatureEncoder

        print("\nfeature matrices")
        wt = load_wildtype_sequences()
        matrices = {
            "ordinal": OrdinalEncoder(scale=False).fit_transform(df),
            "onehot": OneHotEncoder(scale=False).fit_transform(df),
            "fullseq": FullSequenceEncoder(scale=False).fit_transform(df, wildtype_sequences=wt),
            "combined": CombinedFeatureEncoder().fit_transform(df),
            "engineered": EngineeredFeatureEncoder().fit_transform(df),
        }
        for name, X in matrices.items():
            X = np.asarray(X, dtype=float)
            check(f"{name} rows", X.shape[0], len(df))
            check(f"{name} finite", bool(np.isfinite(X).all()) and not np.isnan(X).any(), True)
            print(f"       {name}: {X.shape[1]} features")
        check("combined features", matrices["combined"].shape[1], 50)

    print()
    if FAILS:
        print(f"{len(FAILS)} check(s) FAILED:")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
