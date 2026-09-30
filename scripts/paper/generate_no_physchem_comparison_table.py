#!/usr/bin/env python3
"""Generate the No-PhysChem vs all-encodings comparison LaTeX table.

For every (PDB structure, encoding) combination — including the new
``combined_no_physchem`` encoding — this script selects the best model by
macro ΔF1 (mixed − human-only) and reports the per-class F1 scores
(LoF, NnE, GoF) for both the human-only and mixed training conditions
plus their delta.

The resulting booktabs table is written to::

    paper/tables/no_physchem_comparison.tex

Rows are grouped by PDB structure (6BQN, 6WTH, 6WTH+6BQN); within each
group there is one row per encoding.  The largest ΔF1 for each class
within a PDB group is highlighted with ``\\bfseries``.

Usage
-----
    python scripts/paper/generate_no_physchem_comparison_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# ── Import the loaders/constants from the figure script ───────────────
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import generate_v3_paper_figures as g  # noqa: E402

PROJECT_ROOT = _HERE.parent.parent
RESULTS_DIR = g.DEFAULT_RESULTS_DIR
OUT_PATH = PROJECT_ROOT / "paper" / "tables" / "no_physchem_comparison.tex"

TAG = "v3_hpc_species_ssp"

# ── Configuration ─────────────────────────────────────────────────────
PDBS = ["6BQN", "6WTH", "6WTH_6BQN"]
PDB_HEADERS = {
    "6BQN": "6BQN",
    "6WTH": "6WTH",
    "6WTH_6BQN": "6WTH+6BQN",
}

ENCODINGS = ["ordinal", "onehot", "fullseq", "combined", "combined_no_physchem"]
ENC_LABELS = {
    "ordinal": "Ordinal",
    "onehot": "OneHot",
    "fullseq": "FullSeq",
    "combined": "Features",
    "combined_no_physchem": "No-PhysChem",
}

CLASS_LABELS = ["LoF", "NnE", "GoF"]


# ── Helpers ───────────────────────────────────────────────────────────
def _parse_per_class_f1(series):
    """Parse a Series of per_class_f1 JSON strings into an (n, 3) array."""
    parsed = []
    for val in series:
        try:
            parsed.append(json.loads(val) if isinstance(val, str) else val)
        except (json.JSONDecodeError, TypeError):
            parsed.append([np.nan, np.nan, np.nan])
    return np.array(parsed, dtype=float)


def load_all_data():
    """Load combined results DataFrames for every available PDB."""
    all_data = {}
    for pdb in PDBS:
        pdb_dir = RESULTS_DIR / pdb
        if not pdb_dir.is_dir():
            print(f"  WARNING: PDB directory {pdb_dir} not found, skipping")
            continue
        df = g._load_combined_v3_species_results(pdb_dir, tag=TAG)
        if df.empty:
            print(f"  WARNING: No results loaded for {pdb}, skipping")
            continue
        all_data[pdb] = df
        print(f"  {pdb}: {len(df)} rows, "
              f"{df['encoding'].nunique()} encoding(s)")
    return all_data


def best_model_for_encoding(sub):
    """Return (model_name, macro_delta) with the highest macro ΔF1."""
    best_model = None
    best_delta = -np.inf
    for model in g.MODEL_ORDER:
        msub = sub[sub["model"] == model]
        human = msub[msub["condition"] == "human_only"]["macro_f1"]
        mixed = msub[msub["condition"] == "mixed"]["macro_f1"]
        if len(human) == 0 or len(mixed) == 0:
            continue
        delta = float(mixed.mean() - human.mean())
        if delta > best_delta:
            best_delta = delta
            best_model = model
    if best_model is None:
        return None, float("nan")
    return best_model, best_delta


def compute_rows(df):
    """Compute one result row per encoding for a single PDB."""
    rows = []
    for enc in ENCODINGS:
        sub = df[df["encoding"] == enc]
        if sub.empty:
            print(f"    WARNING: no '{enc}' data, omitting row")
            continue

        model, macro_delta = best_model_for_encoding(sub)
        if model is None:
            continue

        msub = sub[sub["model"] == model]
        human = msub[msub["condition"] == "human_only"]
        mixed = msub[msub["condition"] == "mixed"]

        h_pc = _parse_per_class_f1(human["per_class_f1"])
        m_pc = _parse_per_class_f1(mixed["per_class_f1"])

        h_mean = np.nanmean(h_pc, axis=0) if len(h_pc) > 0 else np.full(3, np.nan)
        m_mean = np.nanmean(m_pc, axis=0) if len(m_pc) > 0 else np.full(3, np.nan)
        delta = m_mean - h_mean

        rows.append({
            "encoding": enc,
            "model": model,
            "human": h_mean,
            "mixed": m_mean,
            "delta": delta,
            "macro_delta": macro_delta,
        })
    return rows


def _fmt(value, bold=False):
    """Format a float to 3 decimals, optionally wrapping in \\bfseries."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "---"
    txt = f"{value:.3f}"
    return r"\bfseries " + txt if bold else txt


def build_latex(all_data):
    """Build the full LaTeX table string."""
    # ── Compute rows and per-PDB best delta per class ──
    grouped_rows = []
    for pdb in PDBS:
        if pdb not in all_data:
            continue
        rows = compute_rows(all_data[pdb])
        if not rows:
            continue
        # best delta per class within this PDB
        best_per_class = []
        for k in range(3):
            vals = [r["delta"][k] for r in rows if not np.isnan(r["delta"][k])]
            best_per_class.append(max(vals) if vals else np.nan)

        # best macro delta (informational, used to bold the macro column)
        macro_vals = [r["macro_delta"] for r in rows
                      if not np.isnan(r["macro_delta"])]
        best_macro = max(macro_vals) if macro_vals else np.nan

        grouped_rows.append((pdb, rows, best_per_class, best_macro))

    # ── Header ──
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(
        r"  \caption{Species-transfer performance (human test set) for the "
        r"best model per encoding, comparing the four main encodings against "
        r"the combined encoding without physicochemical features "
        r"(\textit{No-PhysChem}). For each (structure, encoding) pair the best "
        r"model is selected by macro $\Delta F_1$ (mixed $-$ human-only). "
        r"Per-class $F_1$ scores are shown for the human-only ($F_1^{H}$) and "
        r"mixed ($F_1^{M}$) training conditions, together with their difference "
        r"$\Delta$. The largest $\Delta$ per class within each structure block "
        r"is shown in \textbf{bold}.}"
    )
    lines.append(r"  \label{tab:no_physchem_comparison}")
    lines.append(r"  \small")
    lines.append(r"  \begin{tabular}{ll l ccc ccc ccc c}")
    lines.append(r"    \toprule")
    lines.append(
        r"    & & & \multicolumn{3}{c}{LoF} & \multicolumn{3}{c}{NnE} "
        r"& \multicolumn{3}{c}{GoF} & \\"
    )
    lines.append(
        r"    \cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}"
    )
    lines.append(
        r"    Structure & Encoding & Model "
        r"& $F_1^{H}$ & $F_1^{M}$ & $\Delta$ "
        r"& $F_1^{H}$ & $F_1^{M}$ & $\Delta$ "
        r"& $F_1^{H}$ & $F_1^{M}$ & $\Delta$ "
        r"& Macro $\Delta$ \\"
    )
    lines.append(r"    \midrule")

    # ── Body ──
    for gi, (pdb, rows, best_per_class, best_macro) in enumerate(grouped_rows):
        n = len(rows)
        for ri, row in enumerate(rows):
            enc_label = ENC_LABELS.get(row["encoding"], row["encoding"])
            model_label = g.MODEL_LABELS.get(row["model"], row["model"])

            cells = []
            if ri == 0:
                cells.append(
                    r"\multirow{%d}{*}{%s}" % (n, PDB_HEADERS.get(pdb, pdb))
                )
            else:
                cells.append("")
            cells.append(enc_label)
            cells.append(model_label)

            for k in range(3):
                is_best = (
                    not np.isnan(row["delta"][k])
                    and not np.isnan(best_per_class[k])
                    and np.isclose(row["delta"][k], best_per_class[k])
                )
                cells.append(_fmt(row["human"][k]))
                cells.append(_fmt(row["mixed"][k]))
                cells.append(_fmt(row["delta"][k], bold=is_best))

            macro_is_best = (
                not np.isnan(row["macro_delta"])
                and not np.isnan(best_macro)
                and np.isclose(row["macro_delta"], best_macro)
            )
            cells.append(_fmt(row["macro_delta"], bold=macro_is_best))

            lines.append("    " + " & ".join(cells) + r" \\")

        if gi < len(grouped_rows) - 1:
            lines.append(r"    \midrule")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    return "\n".join(lines)


def main():
    print("Loading results...")
    all_data = load_all_data()
    if not all_data:
        raise SystemExit("ERROR: no results data found")

    print("Building LaTeX table...")
    latex = build_latex(all_data)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(latex)
    print(f"→ Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
