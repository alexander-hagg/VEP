#!/usr/bin/env python3
"""
Standalone Feature Importance Analysis (No Model Training)
==========================================================

Computes univariate screening and multicollinearity diagnostics for ALL
encodings and ALL protein structures, producing a self-contained HTML report.

What this script computes (no model training required):
  1. ANOVA F-test        — per-feature linear separability of the 3 classes
  2. Mutual Information   — per-feature non-linear dependency with the target
  3. Spearman correlation — feature–feature cross-correlation matrix
  4. VIF                  — Variance Inflation Factor (multicollinearity)
  5. Feature-group summary— aggregate importance by ablation category

Usage
-----
    python scripts/experiments/run_feature_importance_analysis.py

Output
------
    results/feature_importance_analysis.html   (self-contained report)
"""

import io
import os
import sys
import warnings
import base64
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Plotting — use non-interactive Agg backend before any pyplot import
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

# ---------------------------------------------------------------------------
# scikit-learn / statsmodels
# ---------------------------------------------------------------------------
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.preprocessing import RobustScaler

# ---------------------------------------------------------------------------
# VEP project imports
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from vep.config import PDB_ID, LABEL_MAPPING, FEATURE_GROUPS
from vep.data.loader import load_mutation_data, load_wildtype_sequences
from vep.data.encoders import get_encoder

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ===========================================================================
# CONFIGURATION
# ===========================================================================

ALL_ENCODINGS = ["ordinal", "onehot", "fullseq", "engineered", "combined"]
ALL_PDB_STRUCTURES = ["6BQN", "6WTH", "6WTH_6BQN"]

# Encodings that depend on PDB structure (structural features)
STRUCTURE_DEPENDENT_ENCODINGS = {"engineered", "combined", "noah_original"}

# Label order for ANOVA / MI
LABEL_NAMES = ["loss-of-function", "no-net-effect", "gain-of-function"]
LABEL_TO_INT = {"loss-of-function": 0, "no-net-effect": 1, "gain-of-function": 2}

# ===========================================================================
# HELPERS
# ===========================================================================

def _encode_data(df, encoding: str, wt_sequences: dict | None):
    """Encode data and return (X, y, feature_names)."""
    if encoding == "combined":
        from vep.features.noah_original import CombinedFeatureEncoder
        enc = CombinedFeatureEncoder()
        X = enc.fit_transform(df)
        feature_names = enc.get_feature_names_out()
    elif encoding == "engineered":
        from vep.features.engineered import EngineeredFeatureEncoder
        enc = EngineeredFeatureEncoder()
        X = enc.fit_transform(df)
        feature_names = enc.get_feature_names_out()
    elif encoding == "noah_original":
        from vep.features.noah_original import NoahOriginalFeatureEncoder
        enc = NoahOriginalFeatureEncoder()
        X = enc.fit_transform(df)
        feature_names = enc.feature_names_
    else:
        enc = get_encoder(encoding)
        X = enc.fit_transform(df, wt_sequences)
        # Sequence-based encodings don't have meaningful names
        if hasattr(enc, "feature_names"):
            feature_names = enc.feature_names
        else:
            feature_names = [f"f{i}" for i in range(X.shape[1])]

    y = df["effect"].map(LABEL_TO_INT).values
    return X, y, feature_names


def _compute_anova(X, y, feature_names):
    """ANOVA F-test: F-statistic and p-value per feature."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_stat, p_val = f_classif(X, y)
    return pd.DataFrame({
        "feature": feature_names,
        "F_statistic": f_stat,
        "p_value": p_val,
    }).sort_values("F_statistic", ascending=False).reset_index(drop=True)


def _compute_mutual_info(X, y, feature_names, seed=42):
    """Mutual Information (continuous features vs discrete target)."""
    mi = mutual_info_classif(X, y, random_state=seed, n_neighbors=3)
    return pd.DataFrame({
        "feature": feature_names,
        "mutual_information": mi,
    }).sort_values("mutual_information", ascending=False).reset_index(drop=True)


def _compute_spearman_corr(X, feature_names):
    """Spearman rank correlation matrix (feature–feature)."""
    df = pd.DataFrame(X, columns=feature_names)
    return df.corr(method="spearman")


def _compute_vif(X, feature_names, threshold=1e-6):
    """Variance Inflation Factor per feature.

    Uses the standard OLS-based VIF definition:
        VIF_j = 1 / (1 - R²_j)
    where R²_j is from regressing feature j on all other features.
    """
    from sklearn.linear_model import LinearRegression

    n_samples, n_features = X.shape
    vif_values = np.full(n_features, np.nan)

    for j in range(n_features):
        # Prepare: feature j is target, all others are predictors
        y_j = X[:, j]
        X_j = np.delete(X, j, axis=1)

        # Check if X_j has any variance
        if X_j.shape[1] == 0 or np.std(y_j) < threshold:
            vif_values[j] = 1.0
            continue

        # Check for constant columns in X_j
        col_std = np.std(X_j, axis=0)
        if np.any(col_std < threshold):
            # Drop constant columns
            X_j = X_j[:, col_std >= threshold]

        if X_j.shape[1] == 0:
            vif_values[j] = 1.0
            continue

        lr = LinearRegression()
        lr.fit(X_j, y_j)
        r2 = lr.score(X_j, y_j)

        if abs(1 - r2) < threshold:
            vif_values[j] = np.inf  # Perfect multicollinearity
        else:
            vif_values[j] = 1.0 / (1.0 - r2)

    return pd.DataFrame({
        "feature": feature_names,
        "VIF": vif_values,
    }).sort_values("VIF", ascending=False).reset_index(drop=True)


def _assign_feature_groups(feature_names, encoding: str):
    """Assign each feature to an ablation group (physicochemical, structural,
    sequential_evolutionary, or unknown) based on naming conventions."""
    groups = []
    for name in feature_names:
        name_lower = name.lower()
        if any(kw in name_lower for kw in ["hydrophob", "polarity", "volume",
            "molecular_weight", "charge", "isoelectric", "aromatic",
            "secondary_structure", "blosum", "aa_", "wildtype_aa_",
            "variant_aa_", "wt_", "mt_", "diff_"]):
            groups.append("physicochemical")
        elif any(kw in name_lower for kw in ["rsa", "cbeta", "b_factor",
            "bfactor", "ss_dssp", "dssp", "unmappable", "helix", "sheet",
            "coil"]):
            groups.append("structural")
        elif any(kw in name_lower for kw in ["position", "subunit",
            "species", "aligned_position"]):
            groups.append("sequential_evolutionary")
        else:
            groups.append("other")
    return groups


def _fig_to_base64(fig):
    """Convert a matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return img_b64


# ===========================================================================
# HTML REPORT GENERATION
# ===========================================================================

def _build_html(results: dict) -> str:
    """Build a self-contained HTML report from all results."""
    sections = []

    # ---- CSS ----
    css = """
    <style>
        body { font-family: 'Segoe UI', Arial, sans-serif; margin: 2em; background: #f8f9fa; color: #333; }
        h1 { color: #1a1a2e; border-bottom: 3px solid #0f3460; padding-bottom: 0.3em; }
        h2 { color: #0f3460; margin-top: 2em; border-bottom: 1px solid #ccc; padding-bottom: 0.2em; }
        h3 { color: #16213e; margin-top: 1.5em; }
        h4 { color: #333; margin-top: 1em; }
        table { border-collapse: collapse; margin: 1em 0; width: 100%; font-size: 0.9em; }
        th, td { border: 1px solid #ddd; padding: 6px 10px; text-align: left; }
        th { background: #0f3460; color: white; }
        tr:nth-child(even) { background: #f2f2f2; }
        .card { background: white; border-radius: 8px; padding: 1.5em; margin: 1em 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold; }
        .badge-high { background: #dc3545; color: white; }
        .badge-moderate { background: #ffc107; color: #333; }
        .badge-low { background: #28a745; color: white; }
        .badge-info { background: #17a2b8; color: white; }
        .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1em; }
        .summary-item { background: #e9ecef; padding: 1em; border-radius: 6px; text-align: center; }
        .summary-item .num { font-size: 1.8em; font-weight: bold; color: #0f3460; }
        .summary-item .label { font-size: 0.85em; color: #666; }
        img { max-width: 100%; height: auto; margin: 1em 0; border: 1px solid #ddd; border-radius: 4px; }
        .toc { background: white; padding: 1em 2em; border-radius: 8px; margin: 1em 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .toc a { color: #0f3460; text-decoration: none; }
        .toc a:hover { text-decoration: underline; }
        .toc ul { list-style-type: none; padding-left: 1em; }
        .toc > ul { padding-left: 0; }
        .warn { background: #fff3cd; border: 1px solid #ffc107; padding: 0.5em 1em; border-radius: 4px; margin: 0.5em 0; }
        .info { background: #d1ecf1; border: 1px solid #17a2b8; padding: 0.5em 1em; border-radius: 4px; margin: 0.5em 0; }
        .vif-inf { color: #dc3545; font-weight: bold; }
        .vif-high { color: #dc3545; }
        .vif-mod { color: #ffc107; }
        .vif-ok { color: #28a745; }
    </style>
    """

    # ---- TOC ----
    toc_items = []
    for enc in results:
        for pdb in results[enc]:
            key = f"{enc}_{pdb}"
            toc_items.append(f'<li><a href="#{key}">{enc} @ {pdb}</a></li>')
    toc = f"""
    <div class="toc">
        <h3>Table of Contents</h3>
        <ul>{''.join(toc_items)}</ul>
    </div>
    """

    # ---- Per (encoding, PDB) section ----
    body_parts = []
    for enc in results:
        for pdb in results[enc]:
            r = results[enc][pdb]
            key = f"{enc}_{pdb}"

            # Summary stats
            n_features = r["n_features"]
            n_samples = r["n_samples"]
            n_high_vif = r["n_high_vif"]
            n_corr_pairs = r["n_high_corr_pairs"]

            # Top ANOVA
            top_anova = r["anova"].head(5).to_html(index=False, float_format="%.4f")
            # Top MI
            top_mi = r["mutual_info"].head(5).to_html(index=False, float_format="%.4f")
            # Top VIF
            top_vif = r["vif"].head(5).to_html(index=False, float_format="%.2f")

            # Feature group summary
            fg = r["feature_group_summary"]
            fg_html = fg.to_html(index=False, float_format="%.2f") if len(fg) > 0 else "<p>No group assignment available.</p>"

            # Images
            corr_img = f'<img src="data:image/png;base64,{r["corr_plot"]}" alt="Correlation matrix">'
            anova_img = f'<img src="data:image/png;base64,{r["anova_plot"]}" alt="ANOVA top features">'
            mi_img = f'<img src="data:image/png;base64,{r["mi_plot"]}" alt="Mutual information top features">'
            vif_img = f'<img src="data:image/png;base64,{r["vif_plot"]}" alt="VIF scores">'

            section = f"""
            <div class="card" id="{key}">
                <h2>{enc} encoding &mdash; PDB {pdb}</h2>

                <div class="summary-grid">
                    <div class="summary-item"><div class="num">{n_features}</div><div class="label">Features</div></div>
                    <div class="summary-item"><div class="num">{n_samples}</div><div class="label">Samples</div></div>
                    <div class="summary-item"><div class="num">{n_high_vif}</div><div class="label">High VIF (>{10})</div></div>
                    <div class="summary-item"><div class="num">{n_corr_pairs}</div><div class="label">|r| > 0.7 pairs</div></div>
                </div>

                <h3>1. Univariate Screening — ANOVA F-test</h3>
                <p>F-statistic measures between-class / within-class variance ratio.
                   Higher = more discriminative. Features with p < 0.05 are significant.</p>
                {top_anova}
                {anova_img}

                <h3>2. Univariate Screening — Mutual Information</h3>
                <p>Mutual Information captures any dependency (linear or non-linear)
                   between feature and target. Higher = more informative.</p>
                {top_mi}
                {mi_img}

                <h3>3. Feature–Feature Cross-Correlation (Spearman)</h3>
                <p>Redundant feature pairs (|r| > 0.7) indicate multicollinearity.
                   Tree models handle this gracefully, but importance rankings become
                   unstable when features are highly correlated.</p>
                <div class="info">High-correlation pairs (|r| > 0.7): <strong>{n_corr_pairs}</strong></div>
                {corr_img}

                <h3>4. Variance Inflation Factor (VIF)</h3>
                <p>VIF > 10 indicates severe multicollinearity.
                   VIF > 5 indicates moderate multicollinearity.
                   VIF = ∞ means perfect linear dependence.</p>
                <div class="warn">Features with VIF > 10: <strong>{n_high_vif}</strong></div>
                {top_vif}
                {vif_img}

                <h3>5. Feature Group Summary</h3>
                <p>Aggregated importance by ablation category (mean |F| or MI per group).
                   This bridges per-feature analysis with your ablation study results.</p>
                {fg_html}
            </div>
            """
            body_parts.append(section)

    # ---- Assemble ----
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>VEP Feature Importance Analysis</title>
    {css}
</head>
<body>
    <h1>🔬 VEP Feature Importance Analysis</h1>
    <p>Generated: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}</p>
    <p>No model training required. All metrics computed directly from feature matrices.</p>
    {toc}
    {''.join(body_parts)}
</body>
</html>"""
    return html


# ===========================================================================
# MAIN ANALYSIS
# ===========================================================================

def run_analysis(encoding: str, pdb_id: str, df, wt_sequences) -> dict:
    """Run full feature importance analysis for one (encoding, PDB) combo."""
    print(f"  Encoding={encoding}, PDB={pdb_id} ...", end=" ", flush=True)

    # Set PDB_ID for structure-dependent encodings
    os.environ["PDB_ID"] = pdb_id

    # Encode
    try:
        X, y, feature_names = _encode_data(df, encoding, wt_sequences)
    except Exception as e:
        print(f"SKIP (encoding failed: {e})")
        return None

    n_samples, n_features = X.shape

    # Scale for ANOVA/MI (but not for correlation/VIF which are rank-based)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. ANOVA
    anova_df = _compute_anova(X_scaled, y, feature_names)

    # 2. Mutual Information
    mi_df = _compute_mutual_info(X_scaled, y, feature_names)

    # 3. Spearman correlation
    corr_df = _compute_spearman_corr(X, feature_names)

    # Count high-correlation pairs (upper triangle, |r| > 0.7)
    corr_vals = corr_df.where(np.triu(np.ones(corr_df.shape), k=1).astype(bool))
    high_corr = (corr_vals.abs() > 0.7).sum().sum()

    # 4. VIF
    vif_df = _compute_vif(X, feature_names)
    n_high_vif = int((vif_df["VIF"] > 10).sum())

    # 5. Feature group summary
    groups = _assign_feature_groups(feature_names, encoding)
    group_df = pd.DataFrame({"feature": feature_names, "group": groups})
    # Merge with ANOVA and MI
    merged = group_df.merge(anova_df[["feature", "F_statistic"]], on="feature")
    merged = merged.merge(mi_df[["feature", "mutual_information"]], on="feature")
    fg_summary = merged.groupby("group").agg(
        n_features=("feature", "count"),
        mean_F=("F_statistic", "mean"),
        mean_MI=("mutual_information", "mean"),
        top_feature_by_F=("F_statistic", lambda x: merged.loc[x.idxmax(), "feature"] if len(x) > 0 else ""),
    ).reset_index().sort_values("mean_F", ascending=False)

    # ---- Generate plots ----
    plots = {}

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    cmap = sns.diverging_palette(250, 10, as_cmap=True)
    sns.heatmap(corr_df, mask=mask, cmap=cmap, center=0,
                vmin=-1, vmax=1, square=True,
                cbar_kws={"shrink": 0.8},
                ax=ax)
    ax.set_title(f"Spearman Correlation — {encoding} @ {pdb_id} ({n_features} features)")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    plots["corr"] = _fig_to_base64(fig)

    # ANOVA bar plot (top 15)
    top15 = anova_df.head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#dc3545" if p < 0.05 else "#6c757d" for p in top15["p_value"]]
    bars = ax.barh(range(len(top15)), top15["F_statistic"].values, color=colors[::-1])
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15["feature"].values[::-1], fontsize=9)
    ax.set_xlabel("F-statistic")
    ax.set_title(f"Top 15 Features by ANOVA F-test — {encoding} @ {pdb_id}")
    ax.axvline(0, color="gray", linewidth=0.5)
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#dc3545", label="p < 0.05 (significant)"),
        Patch(facecolor="#6c757d", label="p ≥ 0.05 (not significant)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8)
    fig.tight_layout()
    plots["anova"] = _fig_to_base64(fig)

    # MI bar plot (top 15)
    top15_mi = mi_df.head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top15_mi)), top15_mi["mutual_information"].values,
            color="#0f3460")
    ax.set_yticks(range(len(top15_mi)))
    ax.set_yticklabels(top15_mi["feature"].values[::-1], fontsize=9)
    ax.set_xlabel("Mutual Information (nats)")
    ax.set_title(f"Top 15 Features by Mutual Information — {encoding} @ {pdb_id}")
    fig.tight_layout()
    plots["mi"] = _fig_to_base64(fig)

    # VIF bar plot (top 20)
    top20_vif = vif_df.head(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    vif_vals = top20_vif["VIF"].values
    vif_colors = []
    for v in vif_vals:
        if np.isinf(v):
            vif_colors.append("#dc3545")
        elif v > 10:
            vif_colors.append("#dc3545")
        elif v > 5:
            vif_colors.append("#ffc107")
        else:
            vif_colors.append("#28a745")
    ax.barh(range(len(top20_vif)), np.clip(vif_vals, 0, 50), color=vif_colors[::-1])
    ax.set_yticks(range(len(top20_vif)))
    ax.set_yticklabels(top20_vif["feature"].values[::-1], fontsize=9)
    ax.set_xlabel("VIF (clipped at 50 for visibility)")
    ax.set_title(f"Top 20 Features by VIF — {encoding} @ {pdb_id}")
    ax.axvline(10, color="#dc3545", linestyle="--", linewidth=0.8, label="VIF = 10 (severe)")
    ax.axvline(5, color="#ffc107", linestyle="--", linewidth=0.8, label="VIF = 5 (moderate)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plots["vif"] = _fig_to_base64(fig)

    print(f"OK ({n_features} features, {n_samples} samples, "
          f"{n_high_vif} high-VIF, {high_corr} corr-pairs)")

    return {
        "n_features": n_features,
        "n_samples": n_samples,
        "n_high_vif": n_high_vif,
        "n_high_corr_pairs": int(high_corr),
        "anova": anova_df,
        "mutual_info": mi_df,
        "vif": vif_df,
        "corr_matrix": corr_df,
        "feature_group_summary": fg_summary,
        "corr_plot": plots["corr"],
        "anova_plot": plots["anova"],
        "mi_plot": plots["mi"],
        "vif_plot": plots["vif"],
    }


def main():
    print("=" * 70)
    print("VEP Feature Importance Analysis (No Model Training)")
    print("=" * 70)

    # Load data once
    print("\nLoading mutation data (curated source)...")
    df = load_mutation_data(source="curated", use_flag_filter=True)
    print(f"  {len(df)} samples loaded")

    print("Loading wildtype sequences...")
    wt_sequences = load_wildtype_sequences()
    print(f"  {len(wt_sequences)} species loaded")

    results = {}

    for encoding in ALL_ENCODINGS:
        results[encoding] = {}
        pdbs_to_run = ALL_PDB_STRUCTURES if encoding in STRUCTURE_DEPENDENT_ENCODINGS else ["N/A"]

        for pdb in pdbs_to_run:
            r = run_analysis(encoding, pdb, df, wt_sequences)
            if r is not None:
                results[encoding][pdb] = r

    # ---- Generate HTML report ----
    print("\n" + "=" * 70)
    print("Generating HTML report...")
    html = _build_html(results)

    out_dir = _REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "feature_importance_analysis.html"
    with open(out_path, "w") as f:
        f.write(html)

    print(f"Report saved to: {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()