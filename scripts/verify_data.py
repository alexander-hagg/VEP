#!/usr/bin/env python
"""Verify that the shipped data is the data the experiments used.

This is the gate for "the data in this repository is the data the experiments
used". It checks three layers:

1. the curated CSV and the 296-variant analysis set against the counts the
   manuscript reports;
2. the provenance chain (raw -> cleaned -> conflicts -> final);
3. every feature matrix the manuscript's encodings produce, built from
   ``data/`` — shapes, and the absence of NaN/inf.

Run from the repository root:

    python scripts/verify_data.py            # exit 0 = all checks pass
    python scripts/verify_data.py --features # also build the feature matrices (~2 min)

The feature check is skipped by default because it needs biopython and parses
the three structures; add ``--features`` to include it.

The expected values below are literals on purpose: they are the numbers the
manuscript claims, so a change in the data fails the gate. If
``paper/tables/stats.tex`` is present, its macros are compared against them and
any disagreement is reported as a warning — the manuscript is not part of this
repository, and its tables may be older than the data.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Counts the manuscript reports for the analysis set (use_flag == "Y").
EXPECTED = {
    "nTotal": 296,
    "nHuman": 71,
    "nMouse": 225,
    "nGoF": 113,
    "nLoF": 45,
    "nNnE": 138,
    "nAlpha": 141,
    "nBeta": 53,
    "nGamma": 102,
    "nSources": 26,
    "nUniqPos": 230,
    "nNaSelf": 184,
    "nElectrophys": 112,
    "nRaw": 502,
    "nCleaned": 362,
    "nConflicting": 76,
}

FAILS: list[str] = []
WARNINGS: list[str] = []


def check(name: str, got, expected) -> None:
    ok = got == expected
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: got {got!r}, expected {expected!r}")
    if not ok:
        FAILS.append(f"{name}: got {got!r}, expected {expected!r}")


def paper_macros() -> dict[str, str]:
    """Read the auto-generated macros from paper/tables/stats.tex, if present."""
    path = ROOT / "paper" / "tables" / "stats.tex"
    if not path.exists():
        return {}
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", path.read_text()))


def int_macro(macros: dict[str, str], key: str) -> int | None:
    raw = macros.get(key)
    if raw is None:
        return None
    m = re.match(r"-?\d+", raw.strip())
    return int(m.group()) if m else None


def compare_macros(macros: dict[str, str]) -> None:
    """Report (do not fail on) disagreement with the manuscript's stats.tex."""
    if not macros:
        return
    print("\nmanuscript macros (paper/tables/stats.tex, informational)")
    for key, expected in EXPECTED.items():
        got = int_macro(macros, key)
        if got is None:
            continue
        status = "ok  " if got == expected else "stale"
        print(f"  {status} {key}: stats.tex {got}, data {expected}")
        if got != expected:
            WARNINGS.append(f"{key}: stats.tex has {got}, the data gives {expected}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true", help="also build all feature matrices")
    args = ap.parse_args()

    import pandas as pd

    from vep.config import PROVENANCE_DIR
    from vep.data.loader import CURATED_MUTATION_FILE, load_mutation_data

    # ── 1. curated dataset ────────────────────────────────────────────────
    print("curated dataset")
    raw = pd.read_csv(CURATED_MUTATION_FILE)
    check("rows in CSV", len(raw), 306)
    df = load_mutation_data(source="curated", use_flag_filter=True)
    check("rows used (use_flag == Y)", len(df), EXPECTED["nTotal"])
    check("human", int((df.species == "human").sum()), EXPECTED["nHuman"])
    check("mouse", int((df.species == "mouse").sum()), EXPECTED["nMouse"])

    for label, macro in [
        ("gain-of-function", "nGoF"),
        ("loss-of-function", "nLoF"),
        ("no-net-effect", "nNnE"),
    ]:
        check(label, int((df.effect == label).sum()), EXPECTED[macro])

    for sub, key in [("alpha", "nAlpha"), ("beta", "nBeta"), ("gamma", "nGamma")]:
        check(f"subunit {sub}", int((df.protein_subunit == sub).sum()), EXPECTED[key])

    check("distinct PMIDs", int(df.pmid.nunique()), EXPECTED["nSources"])
    # Assay split the manuscript reports: the two groups sum to nTotal.
    mt = df.measuring_technique.astype(str).str.lower()
    n_self = int(mt.str.contains("self", na=False).sum())
    n_ephys = int((mt.str.contains("electrophys", na=False) & ~mt.str.contains("self", na=False)).sum())
    check("Na+ self-inhibition assays", n_self, EXPECTED["nNaSelf"])
    check("other electrophysiology assays", n_ephys, EXPECTED["nElectrophys"])
    check("assay groups sum to nTotal", n_self + n_ephys, EXPECTED["nTotal"])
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
    if raw_csv.exists():
        check("raw entries", sum(1 for _ in raw_csv.open()) - 1, EXPECTED["nRaw"])
    if cleaned_csv.exists():
        check("cleaned entries", len(pd.read_csv(cleaned_csv, sep=";")), EXPECTED["nCleaned"])
    if curated_csv.exists():
        cur = pd.read_csv(curated_csv)
        use_col = next((c for c in cur.columns if "Use (based on" in c), None)
        if use_col is not None:
            cur = cur[cur[use_col].astype(str).str.strip().str.upper() == "Y"]
        check("analysis-set rows", len(cur), EXPECTED["nTotal"])
        # Positions are counted per species: human and mouse numbering frames
        # differ, and this is the grouping the CV splitter uses.
        check(
            "unique positions (species, subunit, position)",
            int(cur.groupby(["Species", "ENaC subunit", "AA position"]).ngroups),
            EXPECTED["nUniqPos"],
        )
    if conflict_csv.exists():
        check("conflicting records", sum(1 for _ in conflict_csv.open()) - 1, EXPECTED["nConflicting"])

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

    compare_macros(paper_macros())

    print()
    if WARNINGS:
        print(f"{len(WARNINGS)} warning(s) — the manuscript's tables are out of date:")
        for w in WARNINGS:
            print(f"  - {w}")
        print("  (regenerate them with scripts/paper/generate_v3_stats_tables.py)")
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED:")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
