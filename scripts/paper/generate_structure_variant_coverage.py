#!/usr/bin/env python3
"""
Structure-variant coverage figure (2 panels).

Panel A — 100 % stacked horizontal bars, one per functional class (LoF, NnE,
          GoF), segmented into three mutually exclusive residue-resolution
          categories:
              * resolved in both 6BQN and 6WTH
              * 6BQN only
              * unresolved by any template
          Raw counts are annotated on each segment and the class total n is
          annotated at the bar.  A one-line note records that the hybrid
          6WTH+6BQN template adds no variant residues over 6BQN (it is
          identical for variant residues) and is therefore not drawn.

Panel B — coverage (resolved fraction) vs per-class F1 in the *mixed* training
          condition, one point per (model, template, class) using the Features
          (``combined``) encoding only.  Colour encodes class, marker shape
          encodes model.  A horizontal bracket spans each functional class,
          labelled with the class name and the two template positions (6WTH,
          6BQN) underneath.

          Four variants are produced: for the Features (``combined``) and
          NoPhysChem (``combined_no_physchem``) encodings, each in a top-3 and
          an all-architectures version.  The all-models variant increases the
          number of points used to fit the class fixed-effects model.

          To disentangle the class-size and coverage effects, a class
          fixed-effects model ``F1 ~ C(class) + coverage`` is fitted: each class
          gets its own intercept but they share a common slope, so the coverage
          coefficient is identified from within-class template variation only.
          Three parallel within-class lines are drawn in the class colours,
          alongside the pooled (confounded) least-squares line as a dashed grey
          line.  Annotations report the pooled Spearman rho/p, the within-class
          slope and its p-value, and ΔR² = R²(class + coverage) − R²(class only).
          An explicit caveat notes that the within-class slope rests on two
          coverage levels per class (a two-point contrast, not a dose–response
          curve).

Output
------
    paper/figures/v3/structure_variant_coverage.{pdf,png}                    (Features, top-3)
    paper/figures/v3/structure_variant_coverage_all_models.{pdf,png}         (Features, all)
    paper/figures/v3/structure_variant_coverage_no_physchem.{pdf,png}        (NoPhysChem, top-3)
    paper/figures/v3/structure_variant_coverage_no_physchem_all_models.{pdf,png}  (NoPhysChem, all)

Usage
-----
    python scripts/paper/generate_structure_variant_coverage.py
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import vep.features.noah_features.config as _noah_cfg
import vep.features.noah_features.structural_features as sf_mod
from vep.features.noah_features.position_features import load_uniprot_sequences
from vep.data.loader import load_mutation_data

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "paper" / "figures" / "v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Publication-quality RC params (fonts embedded, per global plotting rules) ──
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

# ── Constants ─────────────────────────────────────────────────────────────────
PDBS = ["6BQN", "6WTH", "6WTH_6BQN"]
PDB_LABELS = {"6BQN": "6BQN", "6WTH": "6WTH", "6WTH_6BQN": "6WTH+6BQN"}
CLASSES = ["LoF", "NnE", "GoF"]
CLASS_COLORS = {"LoF": "#0072B2", "NnE": "#D55E00", "GoF": "#CC79A7"}

# Segment colours for Panel A (colour-blind friendly)
SEG_COLORS = {
    "both": "#0072B2",        # resolved in both templates
    "6BQN_only": "#56B4E9",   # 6BQN only
    "unresolved": "#D9D9D9",  # unresolved by any template
}
SEG_LABELS = {
    "both": "resolved in both 6BQN and 6WTH",
    "6BQN_only": "6BQN only",
    "unresolved": "unresolved by any template",
}

# Marker shapes for Panel B (assigned dynamically to the selected models;
# at least as many as there are architectures)
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "8", "<", ">"]

# Encodings present in the species-transfer results (used for the top-3 ranking)
RANK_ENCODINGS = ["ordinal", "onehot", "fullseq", "combined"]
SCATTER_ENCODING = "combined"
# NoPhysChem runs are stored separately (all models in one results.csv per seed
# group) under the ``combined_no_physchem`` encoding.
NO_PHYS_CHEM_ENCODING = "combined_no_physchem"

SPECIES_BASE = (
    PROJECT_ROOT / "results" / "zooimprovement_hpc_v3" / "species_transfer"
)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Load variants
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 78)
print("Loading curated mutation data ...")
df = load_mutation_data(source="curated")
df["mutation_position"] = pd.to_numeric(df["mutation_position"], errors="coerce")
df = df.dropna(subset=["mutation_position"]).copy()
df["mutation_position"] = df["mutation_position"].astype(int)

if "modification_type" in df.columns:
    df = df[df["modification_type"].astype(str).str.lower() == "substitution"].copy()


def _effect_class(label: str) -> str | None:
    s = str(label).lower()
    if "gain" in s:
        return "GoF"
    if "loss" in s:
        return "LoF"
    if "no" in s or "neutral" in s or "nne" in s:
        return "NnE"
    return None


df["effect_class"] = df["effect"].map(_effect_class)
df = df.dropna(subset=["effect_class"]).copy()
print(f"  variants: {len(df)}  |  {df['effect_class'].value_counts().to_dict()}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Per-structure residue sets + UniProt -> PDB maps
# ═══════════════════════════════════════════════════════════════════════════════
uniprot_seqs = load_uniprot_sequences()

pdb_res_sets: dict[str, dict[str, set[int]]] = {}
pdb_maps: dict[str, dict] = {}

for pdb_id in PDBS:
    _noah_cfg.PDB_ID = pdb_id
    importlib.reload(sf_mod)
    res = sf_mod.load_data_resources()
    structure = res["structure"]

    pdb_res_sets[pdb_id] = {}
    for subunit, chain_id in _noah_cfg.SUBUNIT_TO_CHAIN.items():
        try:
            chain = structure[0][chain_id]
            resnums = {r.id[1] for r in chain.get_residues() if r.id[0] == " "}
        except KeyError:
            resnums = set()
        pdb_res_sets[pdb_id][subunit] = resnums

    pdb_maps[pdb_id] = sf_mod.build_wildtype_to_structure_maps(uniprot_seqs, structure)
    print(f"  {pdb_id}: "
          + ", ".join(f"{s}={len(pdb_res_sets[pdb_id][s])}" for s in pdb_res_sets[pdb_id]))


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Variant -> residue resolution
# ═══════════════════════════════════════════════════════════════════════════════
def _resolved(row: pd.Series, pdb_id: str) -> bool:
    seq_key = f"{row['species']}_{row['protein_subunit']}"
    pos = int(row["mutation_position"])
    pdb_res_id = pdb_maps[pdb_id].get(seq_key, {}).get(pos)
    if pdb_res_id is None:
        return False
    return pdb_res_id[1] in pdb_res_sets[pdb_id].get(row["protein_subunit"], set())


for pdb_id in PDBS:
    df[f"resolved_{pdb_id}"] = df.apply(_resolved, axis=1, pdb_id=pdb_id).astype(bool)

# ── Mutually exclusive resolution composition per class ───────────────────────
# both        : resolved in 6BQN AND 6WTH
# 6BQN_only   : resolved in 6BQN but NOT 6WTH
# 6WTH_only   : resolved in 6WTH but NOT 6BQN  (expected 0 for every class)
# unresolved  : resolved in neither
comp = {c: {} for c in CLASSES}
totals = {}
for cls in CLASSES:
    sub = df[df["effect_class"] == cls]
    n = len(sub)
    totals[cls] = n
    r6b = sub["resolved_6BQN"].to_numpy()
    r6w = sub["resolved_6WTH"].to_numpy()
    comp[cls] = {
        "both": int(np.sum(r6b & r6w)),
        "6BQN_only": int(np.sum(r6b & ~r6w)),
        "6WTH_only": int(np.sum(~r6b & r6w)),
        "unresolved": int(np.sum(~r6b & ~r6w)),
    }

print("\nResolution composition (mutually exclusive):")
for cls in CLASSES:
    c = comp[cls]
    print(f"  {cls} (n={totals[cls]}): both={c['both']}, 6BQN_only={c['6BQN_only']}, "
          f"6WTH_only={c['6WTH_only']}, unresolved={c['unresolved']}")

# ── Coverage fraction per class x template (for Panel B) ──────────────────────
# 6WTH_6BQN is the union of the two templates.
cov = {p: {} for p in PDBS}
for cls in CLASSES:
    sub = df[df["effect_class"] == cls]
    n = len(sub)
    cov["6BQN"][cls] = float(sub["resolved_6BQN"].mean()) if n else np.nan
    cov["6WTH"][cls] = float(sub["resolved_6WTH"].mean()) if n else np.nan
    cov["6WTH_6BQN"][cls] = float(
        (sub["resolved_6BQN"] | sub["resolved_6WTH"]).mean()
    ) if n else np.nan

print("\nCoverage fraction (resolved / total):")
for cls in CLASSES:
    print(f"  {cls}: " + "  ".join(
        f"{PDB_LABELS[p]}={cov[p][cls]:.3f}" for p in PDBS))


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Load v3 species-transfer metrics (absolute mixed per-class F1 + macro F1)
# ═══════════════════════════════════════════════════════════════════════════════
# summary.json only stores *deltas* (mixed − human-only) in ``cell_summaries``;
# absolute per-class F1 in the mixed condition is only available in results.csv.
print("\n" + "=" * 78)
print("Inspecting v3 species-transfer results ...")

sample_summary = next(
    SPECIES_BASE.glob("6BQN/v3_hpc_species_ssp_combined_knn_seeds*/summary.json"), None
)
if sample_summary is not None:
    with open(sample_summary) as f:
        _s = json.load(f)
    print(f"  summary.json top-level keys: {list(_s.keys())}")
    if _s.get("cell_summaries"):
        print(f"  cell_summaries[0] keys: {list(_s['cell_summaries'][0].keys())}")
    print("  -> summary.json holds only DELTAS; no absolute mixed per-class F1.")

sample_csv = next(
    SPECIES_BASE.glob("6BQN/v3_hpc_species_ssp_combined_knn_seeds*/results.csv"), None
)
if sample_csv is not None:
    _c = pd.read_csv(sample_csv, nrows=1)
    print(f"  results.csv columns: {list(_c.columns)}")
    print("  -> using results.csv (absolute per_class_f1 + macro_f1, condition='mixed').")

_DIR_RE = re.compile(r"^v3_hpc_species_ssp_(?P<enc>[a-z_]+?)_(?P<model>.+)_seeds\d+_\d+$")


def _load_template_metrics(template: str) -> dict[tuple[str, str], dict]:
    """Aggregate results.csv over all seed groups for one template.

    Returns ``{(model, encoding): {"macro_f1": float, "per_class_f1": [3]}}``
    where the values are means over all seeds/folds in the *mixed* condition.
    """
    base = SPECIES_BASE / template
    acc: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for d in sorted(base.glob("v3_hpc_species_ssp_*_seeds*")):
        m = _DIR_RE.match(d.name)
        if not m:
            continue
        enc, model = m.group("enc"), m.group("model")
        csv = d / "results.csv"
        if not csv.exists():
            continue
        acc.setdefault((model, enc), []).append(pd.read_csv(csv))

    out: dict[tuple[str, str], dict] = {}
    for key, frames in acc.items():
        frame = pd.concat(frames, ignore_index=True)
        frame = frame[frame["condition"] == "mixed"]
        if frame.empty:
            continue
        pc = np.array(
            [json.loads(v) for v in frame["per_class_f1"]], dtype=float
        )  # columns: (loss, nne, gof) == (LoF, NnE, GoF)
        out[key] = {
            "macro_f1": float(frame["macro_f1"].mean()),
            "per_class_f1": [float(pc[:, i].mean()) for i in range(3)],
        }
    return out


def _load_template_metrics_no_physchem(
    template: str,
) -> dict[tuple[str, str], dict]:
    """Aggregate the NoPhysChem results.csv over all seed groups for one template.

    The NoPhysChem runs store *all* models in a single ``results.csv`` per seed
    group (directory ``v3_hpc_no_physchem_seeds*``), with the model name in a
    column and ``encoding == "combined_no_physchem"``.  Returns the same
    structure as :func:`_load_template_metrics`.
    """
    base = SPECIES_BASE / template
    frames = [
        pd.read_csv(d / "results.csv")
        for d in sorted(base.glob("v3_hpc_no_physchem_seeds*"))
        if (d / "results.csv").exists()
    ]
    out: dict[tuple[str, str], dict] = {}
    if not frames:
        return out
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[frame["condition"] == "mixed"]
    for (model, enc), grp in frame.groupby(["model", "encoding"]):
        pc = np.array([json.loads(v) for v in grp["per_class_f1"]], dtype=float)
        out[(model, enc)] = {
            "macro_f1": float(grp["macro_f1"].mean()),
            "per_class_f1": [float(pc[:, i].mean()) for i in range(3)],
        }
    return out


template_metrics = {t: _load_template_metrics(t) for t in PDBS}
for t in PDBS:
    print(f"  {t}: {len(template_metrics[t])} (model, encoding) cells loaded")

template_metrics_np = {t: _load_template_metrics_no_physchem(t) for t in PDBS}
for t in PDBS:
    print(f"  {t}: {len(template_metrics_np[t])} NoPhysChem (model, encoding) cells loaded")

# ── Rank architectures by mean mixed macro F1 across encodings & templates ────
model_scores: dict[str, list[float]] = {}
for t in PDBS:
    for (model, enc), vals in template_metrics[t].items():
        if enc in RANK_ENCODINGS:
            model_scores.setdefault(model, []).append(vals["macro_f1"])

ranking = sorted(
    ((float(np.mean(v)), m) for m, v in model_scores.items()),
    reverse=True,
)
print("\nArchitecture ranking by mean mixed macro F1 "
      "(averaged over encodings and templates):")
for score, model in ranking:
    print(f"  {model:22s} {score:.4f}")

top3 = [m for _, m in ranking[:3]]
print(f"\nTop-3 architectures: {top3}")

# ── Rank architectures by mean mixed macro F1 for the NoPhysChem encoding ─────
model_scores_np: dict[str, list[float]] = {}
for t in PDBS:
    for (model, enc), vals in template_metrics_np[t].items():
        if enc == NO_PHYS_CHEM_ENCODING:
            model_scores_np.setdefault(model, []).append(vals["macro_f1"])

ranking_np = sorted(
    ((float(np.mean(v)), m) for m, v in model_scores_np.items()),
    reverse=True,
)
print("\nNoPhysChem architecture ranking by mean mixed macro F1:")
for score, model in ranking_np:
    print(f"  {model:22s} {score:.4f}")

top3_np = [m for _, m in ranking_np[:3]]
print(f"\nNoPhysChem top-3 architectures: {top3_np}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4b. Class fixed-effects model: F1 ~ C(class) + lack_of_coverage
# ═══════════════════════════════════════════════════════════════════════════════
def _fit_class_fe_model(dfB: pd.DataFrame) -> dict:
    """Fit ``F1 ~ C(class) + coverage`` (class fixed effects).

    The class fixed effects absorb class size and intrinsic difficulty, so the
    coverage coefficient is identified from *within-class* template variation
    only.  Returns the shared slope, its two-sided p-value, the R² of the full
    and class-only models, ΔR², and the per-class intercepts (shared slope).

    Uses ``statsmodels.formula.api.ols`` if available; otherwise falls back to
    ``numpy.linalg.lstsq`` with a manual two-sided t-test for the coverage
    coefficient.
    """
    classes = list(CLASSES)
    ref = classes[0]
    # Design matrix: intercept + dummies for classes[1:] + coverage
    X = np.column_stack([
        np.ones(len(dfB)),
        *[(dfB["cls"] == c).to_numpy(dtype=float) for c in classes[1:]],
        dfB["coverage"].to_numpy(dtype=float),
    ])
    y = dfB["f1"].to_numpy(dtype=float)
    n, p = X.shape

    try:
        import statsmodels.formula.api as smf  # noqa: WPS433 (optional dep)

        full = smf.ols("f1 ~ C(cls) + coverage", data=dfB).fit()
        class_only = smf.ols("f1 ~ C(cls)", data=dfB).fit()
        slope = float(full.params["coverage"])
        pval_slope = float(full.pvalues["coverage"])
        r2_full = float(full.rsquared)
        r2_class = float(class_only.rsquared)
        # Per-class intercepts: predicted F1 at coverage = 0.
        class_intercepts = {
            c: float(full.predict(pd.DataFrame({"cls": [c], "coverage": [0.0]}))[0])
            for c in classes
        }
        path = "statsmodels.formula.api.ols"
    except Exception as exc:  # noqa: BLE001
        print(f"  statsmodels unavailable/failed ({exc!r}); "
              "falling back to numpy.linalg.lstsq")
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        rss = float(resid @ resid)
        dof = n - p
        sigma2 = rss / dof
        xtx_inv = np.linalg.inv(X.T @ X)
        se = float(np.sqrt(sigma2 * xtx_inv[-1, -1]))
        slope = float(beta[-1])
        tstat = slope / se
        pval_slope = float(2.0 * scipy_stats.t.sf(abs(tstat), dof))
        tss = float(((y - y.mean()) ** 2).sum())
        r2_full = 1.0 - rss / tss
        # Class-only model (drop the coverage column).
        Xc = X[:, :-1]
        beta_c, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        rss_c = float(((y - Xc @ beta_c) ** 2).sum())
        r2_class = 1.0 - rss_c / tss
        # Per-class intercepts: beta[0] + dummy coefficient.
        class_intercepts = {ref: float(beta[0])}
        for i, c in enumerate(classes[1:], start=1):
            class_intercepts[c] = float(beta[0] + beta[i])
        path = "numpy.linalg.lstsq"

    return {
        "slope": slope,
        "pval_slope": pval_slope,
        "r2_full": r2_full,
        "r2_class": r2_class,
        "delta_r2": r2_full - r2_class,
        "class_intercepts": class_intercepts,
        "path": path,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Figure builder
# ═══════════════════════════════════════════════════════════════════════════════
def build_figure(models: list[str], out_stem: str,
                 model_legend_ncol: int = 1,
                 metrics: dict | None = None,
                 scatter_encoding: str = SCATTER_ENCODING,
                 encoding_label: str = "Features") -> dict:
    """Build the two-panel figure for the given list of architectures.

    ``models`` selects which architectures are drawn in Panel B and used to fit
    the class fixed-effects model.  ``out_stem`` is the output filename stem
    (without extension) written to ``OUTPUT_DIR``.  ``metrics`` is the
    per-template ``{(model, encoding): {...}}`` mapping to read from (defaults to
    the Features ``template_metrics``); ``scatter_encoding`` selects the encoding
    key and ``encoding_label`` is used in the panel title.  Returns a dict of the
    fitted statistics for reporting.
    """
    if metrics is None:
        metrics = template_metrics
    print("\n" + "=" * 78)
    print(f"Generating figure for {len(models)} model(s), "
          f"encoding={encoding_label}: {models}")
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(13.0, 5.0),
        gridspec_kw={"width_ratios": [1.0, 1.7]},
    )
    # Reserve space on the right for the three Panel-B legends and at the bottom
    # for the statistics block, the caveat and the Panel-A legend.
    fig.subplots_adjust(left=0.07, right=0.70, top=0.90, bottom=0.30, wspace=0.35)

    # ── Panel A: 100 % stacked horizontal bars ────────────────────────────────
    ypos = np.arange(len(CLASSES))[::-1]  # LoF on top
    seg_order = ["both", "6BQN_only", "unresolved"]

    for yi, cls in zip(ypos, CLASSES):
        n = totals[cls]
        left = 0.0
        for seg in seg_order:
            cnt = comp[cls][seg]
            frac = cnt / n if n else 0.0
            axA.barh(yi, frac, left=left, height=0.55,
                     color=SEG_COLORS[seg], edgecolor="white", linewidth=0.8)
            if frac > 0.02:
                axA.text(left + frac / 2, yi, f"{cnt}",
                         ha="center", va="center", fontsize=9,
                         color="white" if seg != "unresolved" else "#333333",
                         fontweight="bold")
            left += frac
        # class total n annotation
        axA.text(1.01, yi, f"n={n}", ha="left", va="center",
                 fontsize=10, fontweight="bold", color="#333333")

    axA.set_yticks(ypos)
    axA.set_yticklabels(CLASSES, fontsize=11)
    axA.set_xlim(0, 1.0)
    axA.set_xticks(np.arange(0, 1.01, 0.25))
    axA.set_xticklabels([f"{int(v*100)}%" for v in np.arange(0, 1.01, 0.25)], fontsize=9)
    axA.set_xlabel("share of missense variants", fontsize=10)
    axA.set_title("A  Residue resolution by functional class",
                  fontsize=11, fontweight="bold", loc="left")
    axA.spines[["top", "right"]].set_visible(False)

    # legend for segments
    seg_handles = [Line2D([0], [0], color=SEG_COLORS[s], lw=8) for s in seg_order]
    axA.legend(seg_handles, [SEG_LABELS[s] for s in seg_order],
               loc="upper center", bbox_to_anchor=(0.5, -0.18),
               frameon=False, fontsize=8.5, ncol=1)

    # hybrid annotation (wrapped to Panel A's column width so it never runs
    # underneath Panel B's statistics block)
    axA.text(0.0, -0.42,
             "\n".join(textwrap.wrap(
                 "Hybrid 6WTH+6BQN adds no variant residues over 6BQN "
                 "(identical for variant residues); not drawn as a separate bar.",
                 width=42)),
             transform=axA.transAxes, ha="left", va="top",
             fontsize=8, style="italic", color="#555555")

    # ── Panel B: coverage vs mixed per-class F1 ───────────────────────────────
    marker_map = {m: MARKERS[i % len(MARKERS)] for i, m in enumerate(models)}

    xs, ys, colors, markers, cls_list = [], [], [], [], []
    print("\nPanel B points (model, template, class): coverage -> mixed F1")
    for model in models:
        for t in PDBS:
            vals = metrics[t].get((model, scatter_encoding))
            if vals is None:
                print(f"  WARNING: missing {model}/{scatter_encoding} for {t}")
                continue
            for ci, cls in enumerate(CLASSES):
                coverage = cov[t][cls]
                f1 = vals["per_class_f1"][ci]
                xs.append(coverage)
                ys.append(f1)
                colors.append(CLASS_COLORS[cls])
                markers.append(marker_map[model])
                cls_list.append(cls)
                print(f"  {model:10s} {PDB_LABELS[t]:9s} {cls:3s}  "
                      f"coverage={coverage:.3f}  F1={f1:.3f}")

    xs = np.asarray(xs)
    ys = np.asarray(ys)
    dfB = pd.DataFrame({"f1": ys, "coverage": xs, "cls": cls_list})

    # Deterministic horizontal dodge by template so that coincident points
    # (e.g. 6BQN and 6WTH+6BQN, which share coverage for every class)
    # stay visually separable.  The TRUE x-values are kept for the regression.
    TEMPLATE_DODGE = {"6WTH": 0.0, "6BQN": -0.004, "6WTH_6BQN": 0.004}

    # Draw with per-point markers (matplotlib scatter needs one marker per call)
    for model in models:
        for t in PDBS:
            vals = metrics[t].get((model, scatter_encoding))
            if vals is None:
                continue
            for ci, cls in enumerate(CLASSES):
                axB.scatter(cov[t][cls] + TEMPLATE_DODGE[t],
                            vals["per_class_f1"][ci],
                            c=CLASS_COLORS[cls], marker=marker_map[model], s=90,
                            alpha=0.75, edgecolor="white", linewidth=0.8, zorder=3)

    # ── Class fixed-effects model: F1 ~ C(class) + coverage ───────────────────
    # The class fixed effects absorb class size and intrinsic difficulty, so the
    # coverage coefficient is identified from within-class template variation only.
    print("\n" + "=" * 78)
    print("Class fixed-effects model: F1 ~ C(class) + coverage")
    print("  Class fixed effects absorb class size and intrinsic difficulty; the")
    print("  coverage coefficient is identified from WITHIN-CLASS template variation")
    print("  only (two coverage levels per class -> a two-point contrast).")

    fe = _fit_class_fe_model(dfB)
    slope = fe["slope"]
    pval_slope = fe["pval_slope"]
    # Verification (Frisch–Waugh–Lovell): the shared coverage coefficient from
    # the full model must equal the slope of the within-class-demeaned
    # regression, i.e. the between-class component is fully partialled out.
    _d = dfB.copy()
    _d["f1_dm"] = _d["f1"] - _d.groupby("cls")["f1"].transform("mean")
    _d["cov_dm"] = _d["coverage"] - _d.groupby("cls")["coverage"].transform("mean")
    fwl_slope = float((_d["cov_dm"] * _d["f1_dm"]).sum() / (_d["cov_dm"] ** 2).sum())
    print(f"  FWL within-class slope check = {fwl_slope:.4f}  "
          f"(matches FE slope: {bool(np.isclose(fwl_slope, slope, atol=1e-6))})")
    r2_full = fe["r2_full"]
    r2_class = fe["r2_class"]
    delta_r2 = fe["delta_r2"]
    class_intercepts = fe["class_intercepts"]
    print(f"  path used: {fe['path']}")
    print(f"  within-class slope (coverage) = {slope:.4f}  "
          f"(p = {pval_slope:.4g})")
    print(f"  R2(class only)     = {r2_class:.4f}")
    print(f"  R2(class + coverage) = {r2_full:.4f}")
    print(f"  Delta R2           = {delta_r2:.4f}")

    # Pooled Spearman + pooled least-squares line (the confounded fit)
    rho, pval = scipy_stats.spearmanr(xs, ys)
    pooled_slope, pooled_intercept = np.polyfit(xs, ys, 1)
    xline = np.linspace(xs.min(), xs.max(), 100)
    axB.plot(xline, pooled_slope * xline + pooled_intercept, color="#666666",
             linestyle="--", linewidth=1.2, zorder=2,
             label="pooled least-squares (confounded)")

    # Three parallel within-class lines (shared slope, class-specific intercepts).
    # Each line spans only the x-range occupied by that class's own model points
    # (the TRUE, undodged coverage values used in the regression), plus a tiny
    # 2 % margin so the endpoints are not clipped by the markers.
    for cls in CLASSES:
        b0 = class_intercepts[cls]
        cls_cov = dfB.loc[dfB["cls"] == cls, "coverage"].to_numpy(dtype=float)
        x_min, x_max = float(cls_cov.min()), float(cls_cov.max())
        margin = 0.02 * (x_max - x_min)
        x_cls = np.linspace(x_min - margin, x_max + margin, 100)
        print(f"  {cls}: within-class line x-range = "
              f"[{x_min - margin:.4f}, {x_max + margin:.4f}]  "
              f"(points span [{x_min:.4f}, {x_max:.4f}])")
        axB.plot(x_cls, b0 + slope * x_cls, color=CLASS_COLORS[cls],
                 linestyle="-", linewidth=1.6, zorder=2.5,
                 label=f"{cls} (within-class FE)")

    axB.set_xlabel(
        "coverage  (resolved fraction; "
        "points dodged ±0.004 by template)", fontsize=10)
    axB.set_ylabel("per-class F1  (mixed condition)", fontsize=10)
    axB.set_title(
        f"B  Coverage vs per-class F1  ({encoding_label}, {len(models)} models)",
        fontsize=11, fontweight="bold", loc="left")
    axB.set_xlim(0.55, 0.95)
    axB.set_ylim(0.0, 0.7)
    axB.spines[["top", "right"]].set_visible(False)
    axB.grid(alpha=0.25, linestyle=":")
    axB.set_axisbelow(True)

    # ── Class brackets: one horizontal bracket per functional class, with the
    #    class label above and the two template positions (6WTH, 6BQN) below. ─
    BRACKET_Y = 0.655
    BRACKET_TICK = 0.010
    for cls in CLASSES:
        cls_x = [cov[t][cls] + TEMPLATE_DODGE[t] for t in PDBS]
        x0, x1 = min(cls_x) - 0.008, max(cls_x) + 0.008
        axB.plot([x0, x0, x1, x1],
                 [BRACKET_Y - BRACKET_TICK, BRACKET_Y, BRACKET_Y,
                  BRACKET_Y - BRACKET_TICK],
                 color="#333333", lw=1.0, clip_on=False, zorder=4)
        axB.text((x0 + x1) / 2, BRACKET_Y + 0.006, cls,
                 ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color="#333333", zorder=4)
        # template labels underneath the bracket
        axB.text(cov["6WTH"][cls], BRACKET_Y - BRACKET_TICK - 0.004, "6WTH",
                 ha="center", va="top", fontsize=7.5, color="#555555", zorder=4)
        axB.text(cov["6BQN"][cls], BRACKET_Y - BRACKET_TICK - 0.004, "6BQN",
                 ha="center", va="top", fontsize=7.5, color="#555555", zorder=4)

    # Statistics annotation: pooled Spearman, within-class slope, ΔR².
    # Placed BELOW the axes (outside the plotting area) so it cannot overlap data.
    axB.text(0.0, -0.28,
             f"pooled Spearman ρ = {rho:.3f}  (p = {pval:.3g}, n = {len(xs)})\n"
             f"within-class slope (coverage) = {slope:.3f}  (p = {pval_slope:.3g})\n"
             f"ΔR² = {delta_r2:.3f}  (R² class-only = {r2_class:.3f})",
             transform=axB.transAxes, ha="left", va="top", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#999999", lw=0.6))

    # confounding caveat (placed below the statistics block, outside the axes)
    axB.text(0.0, -0.52,
             "within-class slope rests on two coverage levels per class "
             "(a two-point contrast, not a dose–response curve)",
             transform=axB.transAxes, ha="left", va="top", fontsize=8,
             style="italic", color="#555555")

    # ── Legends: all placed OUTSIDE the axes, to the right of Panel B ─────────
    class_handles = [Line2D([0], [0], marker="o", color="none",
                            markerfacecolor=CLASS_COLORS[c], markeredgecolor="#333333",
                            markersize=8, label=c) for c in CLASSES]
    model_handles = [Line2D([0], [0], marker=marker_map[m], color="none",
                            markerfacecolor="#BBBBBB", markeredgecolor="#333333",
                            markersize=8, label=m) for m in models]
    line_handles = [
        Line2D([0], [0], color="#333333", linestyle="-", lw=1.6),
        Line2D([0], [0], color="#666666", linestyle="--", lw=1.4),
    ]
    line_labels = ["within-class (fixed effects)", "pooled"]

    fig.legend(handles=class_handles, title="class",
               loc="upper left", bbox_to_anchor=(1.02, 1.0),
               bbox_transform=axB.transAxes, frameon=False,
               fontsize=8.5, title_fontsize=9)
    fig.legend(handles=model_handles, title="model",
               loc="upper left", bbox_to_anchor=(1.02, 0.66),
               bbox_transform=axB.transAxes, frameon=False,
               fontsize=8.5, title_fontsize=9, ncol=model_legend_ncol)
    fig.legend(handles=line_handles, labels=line_labels, title="line style",
               loc="upper left", bbox_to_anchor=(1.02, 0.34),
               bbox_transform=axB.transAxes, frameon=False,
               fontsize=8.5, title_fontsize=9)

    pdf_path = OUTPUT_DIR / f"{out_stem}.pdf"
    png_path = OUTPUT_DIR / f"{out_stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"\n  -> Saved {pdf_path}")
    print(f"  -> Saved {png_path}")

    return {
        "models": models,
        "rho": rho, "pval": pval, "n": len(xs),
        "slope": slope, "pval_slope": pval_slope,
        "r2_class": r2_class, "r2_full": r2_full, "delta_r2": delta_r2,
        "fe_path": fe["path"],
    }

# ═══════════════════════════════════════════════════════════════════════════════
# 6. Generate the variants: Features and NoPhysChem, top-3 and all models
# ═══════════════════════════════════════════════════════════════════════════════
all_models = [m for _, m in ranking]
all_models_np = [m for _, m in ranking_np]
print(f"\nAll architectures ({len(all_models)}): {all_models}")
print(f"All NoPhysChem architectures ({len(all_models_np)}): {all_models_np}")

results = [
    ("Features / top-3",
     build_figure(top3, "structure_variant_coverage",
                  model_legend_ncol=1, metrics=template_metrics,
                  scatter_encoding=SCATTER_ENCODING, encoding_label="Features")),
    ("Features / all models",
     build_figure(all_models, "structure_variant_coverage_all_models",
                  model_legend_ncol=2, metrics=template_metrics,
                  scatter_encoding=SCATTER_ENCODING, encoding_label="Features")),
    ("NoPhysChem / top-3",
     build_figure(top3_np, "structure_variant_coverage_no_physchem",
                  model_legend_ncol=1, metrics=template_metrics_np,
                  scatter_encoding=NO_PHYS_CHEM_ENCODING,
                  encoding_label="NoPhysChem")),
    ("NoPhysChem / all models",
     build_figure(all_models_np,
                  "structure_variant_coverage_no_physchem_all_models",
                  model_legend_ncol=2, metrics=template_metrics_np,
                  scatter_encoding=NO_PHYS_CHEM_ENCODING,
                  encoding_label="NoPhysChem")),
]

# ── Summary report ────────────────────────────────────────────────────────────
print("\n" + "=" * 78)
print("SUMMARY")
for tag, res in results:
    print(f"\n  [{tag}] models = {res['models']}")
    print(f"    Pooled Spearman rho = {res['rho']:.4f}  "
          f"(p = {res['pval']:.4g}, n = {res['n']} points)")
    print(f"    Within-class FE slope (coverage) = {res['slope']:.4f}  "
          f"(p = {res['pval_slope']:.4g})")
    print(f"    R2(class only) = {res['r2_class']:.4f}   "
          f"R2(class + coverage) = {res['r2_full']:.4f}   "
          f"Delta R2 = {res['delta_r2']:.4f}")
    print(f"    FE model path: {res['fe_path']}")
print("\n  Per-class coverage (resolved fraction):")
for cls in CLASSES:
    print(f"    {cls}: " + "  ".join(f"{PDB_LABELS[p]}={cov[p][cls]:.3f}" for p in PDBS))
print("Done.")
