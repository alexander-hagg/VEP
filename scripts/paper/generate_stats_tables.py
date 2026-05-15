#!/usr/bin/env python3
# %%
"""
Generate statistical tables for the ENaC VEP paper:

  1. Wilcoxon signed-rank test results for mixed vs human-only
     (p-values for each model × encoding, best encoding per model)
     → paper/tables/wilcoxon.tex

  2. Per-class F1 table: LoF / NnE / GoF for the top configurations
     under each training condition
     → paper/tables/perclass_f1.tex

  3. Append dataset-stat macros to paper/tables/stats.tex
     (Wilcoxon summary counts: n_significant, etc.)

Usage:
    python scripts/generate_stats_tables.py
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# ── paths ───────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR  = PROJECT_ROOT / "results" / "species_transfer"
TABLES_DIR   = PROJECT_ROOT / "paper" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

DATASET_SUFFIX = "cleaned_nodup"

# ── pretty labels ────────────────────────────────────────────────────────
MODEL_LABELS = {
    "logistic_regression": "LR",
    "svm_linear":          "SVM-Lin",
    "svm_rbf":             "SVM-RBF",
    "knn":                 "KNN",
    "gaussian_nb":         "GNB",
    "random_forest":       "RF",
    "lightgbm":            "LightGBM",
    "xgboost":             "XGBoost",
    "catboost":            "CatBoost",
    "mlp":                 "MLP",
}
MODEL_ORDER = list(MODEL_LABELS.keys())

ENCODING_LABELS = {
    "ordinal":  "Ordinal",
    "onehot":   "One-hot",
    "fullseq":  "Full-seq",
    "combined": "Features",
}
ENCODING_ORDER = ["ordinal", "onehot", "fullseq", "combined"]

CLASS_LABELS = {"0": "LoF", "1": "NnE", "2": "GoF"}

ALPHA = 0.05  # significance threshold


# ── helpers ─────────────────────────────────────────────────────────────

def load_all_results() -> list[dict]:
    """Load all species-transfer JSON result files for the given dataset."""
    pattern = str(RESULTS_DIR / f"species_transfer_*_{DATASET_SUFFIX}.json")
    files = [
        f for f in glob.glob(pattern)
        if "importance" not in f and "hyperparams" not in f
    ]

    records = []
    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)

        model    = d.get("model_name", "")
        encoding = d.get("encoding", "")
        if model not in MODEL_LABELS or encoding not in ENCODING_LABELS:
            continue

        # Per-seed macro F1 (length = n_seeds, averaged over folds)
        human_seeds = d.get("human_only_per_seed_f1", [])
        mixed_seeds = d.get("mixed_per_seed_f1", [])
        mouse_seeds = d.get("mouse_only_per_seed_f1", [])

        # Per-seed per-class F1 from seed_results → classification_report
        seed_results = d.get("seed_results", [])

        records.append({
            "model":    model,
            "encoding": encoding,
            "human_seeds": np.array(human_seeds),
            "mixed_seeds":  np.array(mixed_seeds),
            "mouse_seeds":  np.array(mouse_seeds),
            "human_mean":  float(d.get("human_only_mean_f1", np.mean(human_seeds))),
            "mixed_mean":   float(d.get("mixed_mean_f1",       np.mean(mixed_seeds))),
            "mouse_mean":   float(d.get("mouse_only_mean_f1",  np.mean(mouse_seeds))),
            "seed_results": seed_results,
        })
    return records


def wilcoxon_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Return two-sided Wilcoxon signed-rank p-value; NaN if all differences zero."""
    diff = a - b
    if np.all(diff == 0):
        return np.nan
    _, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return float(p)


def pvalue_str(p: float) -> str:
    """Format p-value for LaTeX table (text mode)."""
    if np.isnan(p):
        return "---"
    if p < 0.001:
        return "{<}0.001"
    return f"{p:.3f}"


def mean_perclass_f1(seed_results: list, condition: str) -> dict:
    """Average per-class F1 across seeds from classification reports."""
    # condition is 'human_only', 'mixed', or 'mouse_only'
    report_key = f"{condition}_report"
    class_sums = {c: [] for c in ["0", "1", "2"]}
    for sr in seed_results:
        rep = sr.get(report_key, {})
        for c in ["0", "1", "2"]:
            if c in rep:
                class_sums[c].append(rep[c]["f1-score"])
    return {c: (np.mean(v) if v else np.nan) for c, v in class_sums.items()}


# ─────────────────────────────────────────────────────────────────────────
#  1.  Wilcoxon table: mixed vs human-only, all 40 model×encoding combos
# ─────────────────────────────────────────────────────────────────────────

def generate_wilcoxon_table(records: list[dict]) -> None:
    """
    Table: for each model, a row per encoding → mean ΔF1 and p-value.
    Layout: rows = models (10), columns = encodings (4), each cell = Δ / p.
    Produced as a longtable* so it spans both columns.
    """
    # Build lookup
    data = {(r["model"], r["encoding"]): r for r in records}

    n_sig = 0
    n_total = 0

    lines = [
        r"\begin{table*}[htb]",
        r"  \centering",
        r"  \small",
        r"  \caption{Mixed vs.\ human-only training: mean change in macro "
        r"\fone{} ($\Delta \bar{F}_1$) and two-sided Wilcoxon signed-rank $p$-value "
        r"for each model--encoding combination ($n=10$ seed-averaged scores; "
        r"$\alpha=0.05$). Significant improvements ($p<0.05$, $\Delta \bar{F}_1>0$) "
        r"are shown in bold; significant degradations are italicised. "
        r"The random baseline macro \fone{} is 0.328.}",
        r"  \label{tab:wilcoxon}",
        r"  \begin{tabular}{l" + "rr" * len(ENCODING_ORDER) + "}",
        r"    \toprule",
    ]

    # Header row 1: encoding group labels spanning 2 cols each
    enc_headers = " & ".join(
        r"\multicolumn{2}{c}{" + ENCODING_LABELS[e] + "}"
        for e in ENCODING_ORDER
    )
    lines.append(r"    & " + enc_headers + r" \\")

    # Header row 2: Δ and p for each encoding
    sub_headers = " & ".join(
        r"$\Delta\bar{F}_1$ & $p$" for _ in ENCODING_ORDER
    )
    lines.append(r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}"
                 r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
    lines.append(r"    Model & " + sub_headers + r" \\")
    lines.append(r"    \midrule")

    for model in MODEL_ORDER:
        row_cells = [MODEL_LABELS.get(model, model)]
        for enc in ENCODING_ORDER:
            rec = data.get((model, enc))
            if rec is None:
                row_cells += ["---", "---"]
                continue

            delta = rec["mixed_mean"] - rec["human_mean"]
            p     = wilcoxon_pvalue(rec["mixed_seeds"], rec["human_seeds"])

            n_total += 1
            sig = (not np.isnan(p)) and (p < ALPHA) and (delta > 0)
            if sig:
                n_sig += 1

            delta_s = f"{delta:+.3f}".replace("-", "$-$")
            p_s     = pvalue_str(p)

            if sig:
                row_cells += [r"\textbf{" + delta_s + "}", r"\textbf{" + p_s + "}"]
            elif (not np.isnan(p)) and (p < ALPHA) and (delta < 0):
                # significant degradation — italicise
                row_cells += [r"\textit{" + delta_s + "}", r"\textit{" + p_s + "}"]
            else:
                row_cells += [delta_s, p_s]

        lines.append("    " + " & ".join(row_cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table*}",
    ]

    out = TABLES_DIR / "wilcoxon.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"  → {out.relative_to(PROJECT_ROOT)}")

    return n_sig, n_total


# ─────────────────────────────────────────────────────────────────────────
#  2.  Per-class F1 table
# ─────────────────────────────────────────────────────────────────────────

def generate_perclass_table(records: list[dict]) -> None:
    """
    Table: Top-performing model in each of the 12 condition × encoding cells.
    Columns: LoF / NnE / GoF F1, for human-only, mixed, mouse-only.
    """
    # For each (encoding, condition) pick the best model by macro F1
    conditions = [
        ("human_only", "human_mean", "Human-only"),
        ("mixed",      "mixed_mean", "Mixed"),
        ("mouse_only", "mouse_mean", "Mouse-only"),
    ]

    # Collect best-model rows to display
    rows = []
    for enc in ENCODING_ORDER:
        enc_records = [r for r in records if r["encoding"] == enc]
        for cond_key, mean_key, cond_label in conditions:
            if not enc_records:
                continue
            best = max(enc_records, key=lambda r: r[mean_key])
            pc = mean_perclass_f1(best["seed_results"], cond_key)
            rows.append({
                "Encoding":  ENCODING_LABELS[enc],
                "Condition": cond_label,
                "Model":     MODEL_LABELS.get(best["model"], best["model"]),
                "Macro":     best[mean_key],
                "LoF":       pc["0"],
                "NnE":       pc["1"],
                "GoF":       pc["2"],
            })

    # Build LaTeX
    lines = [
        r"\begin{table*}[htb]",
        r"  \centering",
        r"  \small",
        r"  \caption{Per-class \fone{} scores for the best model under each "
        r"encoding and training condition. Classes: LoF = loss-of-function, "
        r"NnE = no-net-effect, GoF = gain-of-function. "
        r"Macro \fone{} is the unweighted average of the three class scores. "
        r"Random baseline: macro \fone{} $= 0.328$.}",
        r"  \label{tab:perclass_f1}",
        r"  \begin{tabular}{llll" + "r" * 4 + "}",
        r"    \toprule",
        r"    Encoding & Condition & Model & Macro $F_1$ & "
        r"$F_1$(LoF) & $F_1$(NnE) & $F_1$(GoF) \\",
        r"    \midrule",
    ]

    prev_enc = None
    for row in rows:
        if row["Encoding"] != prev_enc and prev_enc is not None:
            lines.append(r"    \midrule")
        prev_enc = row["Encoding"]

        def fmt(v):
            return f"${v:.3f}$" if not np.isnan(v) else "---"

        cells = [
            row["Encoding"],
            row["Condition"],
            row["Model"],
            fmt(row["Macro"]),
            fmt(row["LoF"]),
            fmt(row["NnE"]),
            fmt(row["GoF"]),
        ]
        lines.append("    " + " & ".join(cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table*}",
    ]

    out = TABLES_DIR / "perclass_f1.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"  → {out.relative_to(PROJECT_ROOT)}")


# ─────────────────────────────────────────────────────────────────────────
#  3.  Append Wilcoxon summary macros to stats.tex
# ─────────────────────────────────────────────────────────────────────────

def append_wilcoxon_macros(n_sig: int, n_total: int, records: list[dict]) -> None:
    """Add \\nSigImprove, \\nWilcoxonTotal, best-p macros, and transfer count
    macros to stats.tex."""
    stats_path = TABLES_DIR / "stats.tex"
    existing = stats_path.read_text()

    # Find best significant improvement (smallest p, positive delta)
    best_p = 1.0
    best_delta = 0.0
    best_model = ""
    best_encoding = ""
    for r in records:
        delta = r["mixed_mean"] - r["human_mean"]
        if delta <= 0:
            continue
        p = wilcoxon_pvalue(r["mixed_seeds"], r["human_seeds"])
        if np.isnan(p):
            continue
        if p < best_p:
            best_p = p
            best_delta = delta
            best_model = MODEL_LABELS.get(r["model"], r["model"])
            best_encoding = ENCODING_LABELS.get(r["encoding"], r["encoding"])

    # Count significant degradations
    n_sig_deg = 0
    for r in records:
        delta = r["mixed_mean"] - r["human_mean"]
        p     = wilcoxon_pvalue(r["mixed_seeds"], r["human_seeds"])
        if (not np.isnan(p)) and p < ALPHA and delta < 0:
            n_sig_deg += 1

    # Feature encoding transfer counts
    feat_records = [r for r in records if r["encoding"] == "combined"]
    n_feat_mouse_above = sum(1 for r in feat_records if r["mouse_mean"] > 0.328)
    n_feat_pos_delta = sum(
        1 for r in feat_records if r["mixed_mean"] - r["human_mean"] > 0
    )

    # Ordinal encoding transfer counts
    ord_records = [r for r in records if r["encoding"] == "ordinal"]
    n_ord_mouse_above = sum(1 for r in ord_records if r["mouse_mean"] > 0.328)
    n_ord_pos_delta = sum(
        1 for r in ord_records if r["mixed_mean"] - r["human_mean"] > 0
    )

    # Mouse-only feature encoding range
    feat_mouse_scores = [(r["mouse_mean"], r) for r in feat_records]
    worst_mouse = min(feat_mouse_scores, key=lambda x: x[0])

    new_macros = (
        f"\n% Wilcoxon test summary\n"
        f"\\newcommand{{\\nSigImprove}}{{{n_sig}}}\n"
        f"\\newcommand{{\\nSigDegrade}}{{{n_sig_deg}}}\n"
        f"\\newcommand{{\\nWilcoxonTotal}}{{{n_total}}}\n"
        f"\\newcommand{{\\bestSigP}}{{${best_p:.3f}$}}\n"
        f"\\newcommand{{\\bestSigDelta}}{{${best_delta:+.3f}$}}\n"
        f"\\newcommand{{\\bestSigModel}}{{{best_model}}}\n"
        f"\\newcommand{{\\bestSigEncoding}}{{{best_encoding}}}\n"
        f"\n% Feature encoding transfer counts\n"
        f"\\newcommand{{\\nFeatMouseAboveBaseline}}{{{n_feat_mouse_above}}}\n"
        f"\\newcommand{{\\nFeatPositiveDelta}}{{{n_feat_pos_delta}}}\n"
        f"\\newcommand{{\\nOrdMouseAboveBaseline}}{{{n_ord_mouse_above}}}\n"
        f"\\newcommand{{\\nOrdPositiveDelta}}{{{n_ord_pos_delta}}}\n"
        f"\n% Mouse-only feature encoding range\n"
        f"\\newcommand{{\\worstMouseFeatF}}{{${worst_mouse[0]:.3f}$}}\n"
        f"\\newcommand{{\\worstMouseFeatModel}}"
        f"{{{MODEL_LABELS.get(worst_mouse[1]['model'], worst_mouse[1]['model'])}}}\n"
    )

    # Avoid duplicate insertion — strip any existing block from Wilcoxon onwards
    if "\\nSigImprove" in existing:
        import re
        cleaned = re.sub(
            r"\n% Wilcoxon test summary\n.*",
            "",
            existing,
            flags=re.DOTALL,
        )
    else:
        cleaned = existing

    stats_path.write_text(cleaned + new_macros)
    print(f"  → Wilcoxon + transfer macros written to paper/tables/stats.tex")


# ─────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse as _ap
    import sys as _sys
    _parser = _ap.ArgumentParser(description="Generate statistical tables for the VEP paper")
    _parser.add_argument(
        "--dataset", default=None,
        help="Dataset suffix to filter on (default: cleaned_nodup)",
    )
    _parser.add_argument(
        "--results-dir", default=None,
        help="Path to species-transfer results directory (default: results/species_transfer)",
    )
    _args = _parser.parse_args()

    _mod = _sys.modules[__name__]
    if _args.results_dir is not None:
        RESULTS_DIR = Path(_args.results_dir)
        _mod.RESULTS_DIR = RESULTS_DIR
    if _args.dataset is not None:
        DATASET_SUFFIX = _args.dataset
        _mod.DATASET_SUFFIX = DATASET_SUFFIX

    print(f"Results dir   : {RESULTS_DIR}")
    print(f"Dataset suffix: {DATASET_SUFFIX}")
    print("Loading results …")
    records = load_all_results()
    print(f"  Loaded {len(records)} model×encoding records")

    print("\nGenerating Wilcoxon table …")
    n_sig, n_total = generate_wilcoxon_table(records)
    print(f"  Significant improvements (p<0.05, Δ>0): {n_sig}/{n_total}")

    print("\nGenerating per-class F1 table …")
    generate_perclass_table(records)

    print("\nUpdating stats.tex macros …")
    append_wilcoxon_macros(n_sig, n_total, records)

    print("\nDone.")
