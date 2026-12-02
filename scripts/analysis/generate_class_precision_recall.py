#!/usr/bin/env python3
"""Generate the per-class precision--recall figure and the integrated LaTeX snippet.

Produces:

* ``paper/figures/class_precision_recall.pdf`` (vector) and ``.png`` -- a single
  three-panel figure (LoF, NnE, GoF) with a shared y-axis and shared horizontal
  legends below the panels.
* ``paper/tables/class_metrics_by_condition.csv`` -- per-class metrics by
  model and training condition.
* ``paper/tables/sparsest_class_analysis.tex`` -- a single injectable snippet
  for ``\\subsection{Cross-Species Augmentation Helps the Sparsest Class}``,
  combining the figure with the species-separability discussion and tables.

All three training conditions (human-only, mouse-only, mixed) are evaluated on
the *same* human holdout, so the precision--recall plane directly exposes
whether a condition moves a model right (higher recall) or up (higher
precision).  Model identity is encoded by marker shape (family) and the
training condition by colour, so no in-plot text labels are needed.

The paper is never edited directly; the ``.tex`` file is meant to be
``\\input`` by the author.

Editable text objects
---------------------
Matplotlib's PDF backend emits each string at the character level: it splits a
label at every kerning pair and writes a separate ``Tj``/``TJ`` run plus a
positioning ``Td`` for each fragment (for example ``recall`` becomes
``(r)Tj 0.39 0 Td (ecall)Tj``).  Math-text labels such as ``$F_1 = 0.2$`` are
split further, one run per font/size change (italic ``F``, a smaller subscript
``1``, then the regular ``= 0.2``).  The result is a PDF in which a vector
editor shows *every letter as its own text object*, which is what makes the
labels impossible to edit as whole strings.  This is a property of the PDF
backend's text emission, not of font embedding: Type 42 embedding only decides
whether the font is embedded, not whether glyphs are grouped.

Consequently the iso-F1 annotations are written as a single plain-text run
(``F1 = 0.2``) instead of mathtext ``$F_1 = ..$``.  Mathtext -- and even a
Unicode subscript glyph, which the PDF converter places in a second font --
would yield multiple runs (the italic ``F``/subscript ``1`` and the regular
digits), so each label would still be several objects.  A single-font,
single-size run is the only form that stays one editable text object.

To keep the text editable we therefore no longer write the PDF with the
matplotlib PDF backend.  Instead we save an SVG with
``matplotlib.rcParams["svg.fonttype"] = "none"`` -- which keeps each label as a
*single* ``<text>`` element (math text being one ``<text>`` with a few
``<tspan>`` style runs) -- and convert that SVG to PDF.  The conversion
preserves the grouped text objects and still embeds the fonts:

* Notes on some builds CairoSVG silently substitutes a fallback font (e.g.
  ``EBGaramond``) for the requested DejaVu Sans; the produced PDF is validated
  and, if the expected font is missing, the Inkscape CLI is used instead.
  Either converter embeds the fonts (``pdffonts`` reports ``emb = yes``).

Dependencies
------------
* ``cairosvg`` (optional) -- preferred SVG to PDF converter, or
* ``inkscape`` (optional CLI) -- fallback converter when CairoSVG is missing or
  produces a wrong-font PDF.

One of the two must be installed; the script raises a clear error if neither is
available.  The ``.png`` raster preview is still produced directly by matplotlib
and is unaffected.

Usage
-----
    python scripts/analysis/generate_class_precision_recall.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PDB_ID", "6BQN")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Keep the text as real text (not outlines) in the intermediate SVG, so each
# label stays a single grouped <text> element; the SVG is then converted to PDF
# (see ``_svg_to_pdf``), which embeds the fonts and preserves that grouping.
# The ``pdf.fonttype``/``ps.fonttype`` Type 42 settings are kept for any direct
# (non-SVG) PDF/PS export so fonts stay embedded and journal-compliant.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))

import nne_hypothesis_lib as lib  # noqa: E402

FIG_DIR = PROJECT_ROOT / "paper" / "figures"
TABLE_DIR = PROJECT_ROOT / "paper" / "tables"

# Canonical class order matches lib.LABELS = [-1, 0, 1] -> (LoF, NnE, GoF).
CLASSES = [
    (0, "LoF", "lof", "loss-of-function"),
    (1, "NnE", "nne", "no-net-effect"),
    (2, "GoF", "gof", "gain-of-function"),
]

# Model families -> marker shape (no in-plot text labels).
MODEL_FAMILY = {
    "logistic_regression": "linear",
    "svm_linear": "linear",
    "svm_rbf": "kernel",
    "random_forest": "tree",
    "lightgbm": "tree",
    "xgboost": "tree",
    "catboost": "tree",
    "knn": "instance",
    "gaussian_nb": "probabilistic",
    "mlp": "neural",
}
FAMILY_MARKERS = {
    "linear": "o",
    "kernel": "s",
    "tree": "^",
    "instance": "D",
    "probabilistic": "v",
    "neural": "P",
}
FAMILY_ORDER = ["linear", "kernel", "tree", "instance", "probabilistic", "neural"]

# Legend labels: family name with the member models in parentheses below.
FAMILY_LABELS = {
    "linear": "linear\n(logistic_regression, svm_linear)",
    "kernel": "kernel\n(svm_rbf)",
    "tree": "tree\n(random_forest, lightgbm, xgboost, catboost)",
    "instance": "instance\n(knn)",
    "probabilistic": "probabilistic\n(gaussian_nb)",
    "neural": "neural\n(mlp)",
}

ISO_F1_LEVELS = [0.2, 0.4, 0.6, 0.8]

# Precision at which each iso-F1 curve is annotated.  Every label is drawn
# horizontally near the top of the panel, but at a different height per level
# so the four labels form a staircase in the (empty) upper region; this keeps
# them legible and clear of both the scatter points and one another.
ISO_F1_LABEL_PRECISION = {0.2: 0.72, 0.4: 0.80, 0.6: 0.88, 0.8: 0.96}

FIG_STEM = "class_precision_recall"
FIG_STEM_DELTA = "class_precision_recall_delta"

# Delta-figure arrow colours encode the *effect* of the movement (sign of the
# paired ΔF1), not the target condition -- the target is already given by the
# row.  Green = F1 improves, red = F1 degrades.
DELTA_COLORS = {"improve": "#55A868", "degrade": "#C44E52"}

FIG_CAPTION = (
    "Per-class precision--recall by model and training condition for LoF "
    "(left), NnE (centre), and GoF (right). Colour denotes the training "
    "condition and marker shape the model family; all three conditions are "
    "evaluated on the same human holdout, so a point that moves right gains "
    "recall and a point that moves up gains precision. For LoF, the sparsest "
    "class, mixed training moves several models up and to the right. For NnE, "
    "mouse-only points move right (higher recall) rather than up (higher "
    "precision), consistent with a training-prior/recall effect rather than "
    "better NnE discrimination, and mixed training does not recover the gain. "
    "GoF, the largest human class, is comparatively stable across conditions."
)


def _iso_f1_curve(f1: float, recall: np.ndarray) -> np.ndarray:
    """Precision as a function of recall for a fixed F1 iso-curve."""
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = f1 * recall / (2.0 * recall - f1)
    precision[precision < 0] = np.nan
    precision[precision > 1] = np.nan
    return precision


def _draw_panel(ax, summary: pd.DataFrame, class_label: str, show_ylabel: bool) -> None:
    """Draw one precision--recall panel (colour = condition, marker = family)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    recall_grid = np.linspace(0.01, 1.0, 400)
    for f1 in ISO_F1_LEVELS:
        prec = _iso_f1_curve(f1, recall_grid)
        ax.plot(recall_grid, prec, linestyle=":", color="grey", linewidth=0.8, zorder=1)

        # Annotate each iso-F1 curve with a horizontal ``F1 = x`` label placed
        # on the curve near the top of the panel.  Each level sits at a
        # different height, so the labels form a legible staircase that clears
        # the scatter points.
        #
        # The label is written as a single plain-text run (``F1 = 0.2``) rather
        # than mathtext ``$F_1 = ..$``.  Mathtext -- and even a Unicode
        # subscript glyph -- would use a second font/size run (the subscript),
        # which the converted PDF then splits into separate text objects; a
        # single-font, single-size run stays one editable text object.
        p_lab = ISO_F1_LABEL_PRECISION.get(f1)
        if p_lab is not None:
            r_lab = f1 * p_lab / (2.0 * p_lab - f1)
            if 0.0 <= r_lab <= 1.0:
                ax.annotate(
                    f"F1 = {f1:g}",
                    xy=(r_lab, p_lab),
                    xytext=(2, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8,
                    color="0.3",
                    zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.8),
                )

    for condition in lib.COND_ORDER:
        sub = summary[summary["condition"] == condition]
        for family in FAMILY_ORDER:
            fam = sub[sub["model"].map(MODEL_FAMILY) == family]
            if fam.empty:
                continue
            ax.scatter(
                fam["recall_mean"],
                fam["precision_mean"],
                s=64,
                marker=FAMILY_MARKERS[family],
                color=lib.COND_COLORS[condition],
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )

    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0.0", "0.5", "1.0"])
    ax.set_xlabel("recall", fontsize=13)
    ax.set_title(class_label, fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(alpha=0.2)
    if show_ylabel:
        ax.set_ylabel("Precision", fontsize=13)


def _paired_delta_p(res: pd.DataFrame, model: str, class_idx: int,
                    target_condition: str) -> tuple:
    """Paired Wilcoxon p-value and mean ΔF1 for human-only vs a target condition.

    Runs are paired on ``(outer_seed, fold)`` -- *not* the raw ``seed``, which
    carries a per-condition offset (``CONDITION_OFFSET``) and would therefore
    never match across conditions.  The test is two-sided on the per-class F1
    difference, matching the significance testing used in the paper tables.
    Returns ``(p, mean_delta)`` or ``(nan, nan)`` when the test is not defined
    (fewer than two paired runs, or all differences zero).
    """
    from scipy import stats as _stats

    hum = res[(res["model"] == model) & (res["condition"] == "human_only")]
    tgt = res[(res["model"] == model) & (res["condition"] == target_condition)]
    if hum.empty or tgt.empty:
        return float("nan"), float("nan")

    merged = pd.merge(hum, tgt, on=["outer_seed", "fold"], suffixes=("_h", "_t"))
    if len(merged) < 2:
        return float("nan"), float("nan")

    f1_h = np.array([x[class_idx] for x in merged["per_class_f1_h"]], dtype=float)
    f1_t = np.array([x[class_idx] for x in merged["per_class_f1_t"]], dtype=float)
    delta = f1_t - f1_h
    valid = delta[~np.isnan(delta)]
    if len(valid) < 2 or np.allclose(valid, 0.0):
        return float("nan"), float("nan")
    try:
        _, p = _stats.wilcoxon(valid, zero_method="wilcox", alternative="two-sided")
    except (ValueError, ZeroDivisionError):
        return float("nan"), float("nan")
    return float(p), float(np.mean(valid))


def _draw_delta_panel(ax, res: pd.DataFrame, class_idx: int, class_label: str,
                      target_condition: str, show_ylabel: bool,
                      show_title: bool, show_f1_labels: bool) -> None:
    """Precision--recall panel showing significant human->target movements.

    For every model whose paired ΔF1 (human-only vs ``target_condition``) is
    significant (p<0.05), an arrow is drawn from the human-only point to the
    target point.  The arrowhead marker encodes the model family, so the reader
    can see *where* each model moves.
    """
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    recall_grid = np.linspace(0.01, 1.0, 400)
    for f1 in ISO_F1_LEVELS:
        prec = _iso_f1_curve(f1, recall_grid)
        ax.plot(recall_grid, prec, linestyle=":", color="grey", linewidth=0.8, zorder=1)
        if not show_f1_labels:
            continue
        p_lab = ISO_F1_LABEL_PRECISION.get(f1)
        if p_lab is not None:
            r_lab = f1 * p_lab / (2.0 * p_lab - f1)
            if 0.0 <= r_lab <= 1.0:
                ax.annotate(
                    f"F1 = {f1:g}",
                    xy=(r_lab, p_lab),
                    xytext=(2, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8,
                    color="0.3",
                    zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.8),
                )

    summary = lib.per_class_summary(res, class_idx=class_idx)
    ls = "--" if target_condition == "mouse_only" else "-"
    for model in sorted(res["model"].unique()):
        hum = summary[(summary["model"] == model) & (summary["condition"] == "human_only")]
        if hum.empty:
            continue
        family = MODEL_FAMILY.get(model)
        if family is None:
            continue
        p, delta = _paired_delta_p(res, model, class_idx, target_condition)
        if not np.isfinite(p) or p >= 0.05:
            continue
        color = DELTA_COLORS["improve"] if delta > 0 else DELTA_COLORS["degrade"]
        tgt = summary[(summary["model"] == model) & (summary["condition"] == target_condition)]
        if tgt.empty:
            continue
        hx = float(hum["recall_mean"].iloc[0])
        hy = float(hum["precision_mean"].iloc[0])
        tx = float(tgt["recall_mean"].iloc[0])
        ty = float(tgt["precision_mean"].iloc[0])
        ax.annotate(
            "", xy=(tx, ty), xytext=(hx, hy),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6,
                            linestyle=ls, shrinkA=2, shrinkB=2),
            zorder=4,
        )
        ax.scatter([tx], [ty], s=46, marker=FAMILY_MARKERS[family],
                   color=color, edgecolor="white", linewidth=0.5, zorder=5)
        # Human-only origin of the significant movement: same family shape as
        # the arrowhead, but neutral grey, so the model is identifiable at both
        # ends of the arrow.
        ax.scatter([hx], [hy], s=40, marker=FAMILY_MARKERS[family],
                   color="0.45", edgecolor="white", linewidth=0.5, zorder=5)

    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0.0", "0.5", "1.0"])
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.2)
    if show_title:
        ax.set_title(class_label, fontsize=14)
    if show_ylabel:
        ax.set_ylabel("Precision", fontsize=13)


def _svg_to_pdf(svg_path: Path, pdf_path: Path) -> str:
    """Convert ``svg_path`` to ``pdf_path``, keeping text grouped and fonts embedded.

    Preference order (as requested): CairoSVG first, then the Inkscape CLI.
    CairoSVG is *validated* rather than trusted: some builds silently substitute
    a fallback font (e.g. ``EBGaramond``) for the requested DejaVu Sans, which
    would change the appearance and defeat the intended font embedding.  If the
    produced PDF does not reference ``DejaVuSans`` we fall back to Inkscape.

    Returns the name of the converter that was used.
    """
    # 1) CairoSVG (in-process).
    try:
        import cairosvg  # type: ignore
    except Exception:  # noqa: BLE001
        cairosvg = None

    if cairosvg is not None:
        try:
            cairosvg.svg2pdf(url=str(svg_path), write_to=str(pdf_path))
            if b"DejaVuSans" in pdf_path.read_bytes():
                return "cairosvg"
            print("  ! cairosvg substituted a fallback font (no DejaVuSans in "
                  "output); falling back to Inkscape")
        except Exception as exc:  # noqa: BLE001
            print(f"  ! cairosvg failed ({exc}); falling back to Inkscape")

    # 2) Inkscape CLI.
    inkscape = shutil.which("inkscape")
    if inkscape:
        subprocess.run(
            [inkscape, str(svg_path), f"--export-filename={pdf_path}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return "inkscape"

    raise RuntimeError(
        "Neither CairoSVG (with correct font substitution) nor the Inkscape CLI "
        "is available.  Install one of them -- e.g. `pip install cairosvg` or "
        "the `inkscape` package -- so the SVG->PDF step can group each label "
        "into a single text object while keeping the fonts embedded."
    )


def _plot_delta_combined(res: pd.DataFrame) -> None:
    """Delta figure: 2x3 grid, top row human->mouse-only, bottom human->mixed."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 6.2), sharex=True, sharey=True)

    rows = [
        ("mouse_only", "Human → mouse-only"),
        ("mixed", "Human → mixed"),
    ]
    for r, (target, _row_label) in enumerate(rows):
        for c, (class_idx, class_label, _stem, _name) in enumerate(CLASSES):
            _draw_delta_panel(
                axes[r][c], res, class_idx, class_label, target,
                show_ylabel=(c == 0), show_title=(r == 0),
                show_f1_labels=(r == 0),
            )

    for c in range(3):
        axes[1][c].set_xlabel("recall", fontsize=13)

    effect_handles = [
        Line2D([], [], color=DELTA_COLORS["improve"], marker=">",
               linestyle="-", markersize=6, label="F1 improves"),
        Line2D([], [], color=DELTA_COLORS["degrade"], marker=">",
               linestyle="-", markersize=6, label="F1 degrades"),
    ]
    fam_handles = [
        Line2D([], [], marker=FAMILY_MARKERS[f], linestyle="", color="grey",
               label=FAMILY_LABELS[f])
        for f in FAMILY_ORDER
    ]
    fig.legend(
        handles=effect_handles, title="Effect (significant ΔF1)",
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), frameon=False,
        fontsize=9.5, title_fontsize=10.5, columnspacing=1.6, handletextpad=0.6,
    )
    fig.legend(
        handles=fam_handles, title="Model family (grey = human-only start)",
        loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.22), frameon=False,
        fontsize=9.5, title_fontsize=10.5, columnspacing=1.2, handletextpad=0.6,
    )

    fig.subplots_adjust(left=0.12, right=0.98, top=0.93, bottom=0.20,
                        hspace=0.16, wspace=0.10)

    # Row labels on the far left, vertically centred on each row.
    for r, (_target, row_label) in enumerate(rows):
        pos = axes[r][0].get_position()
        fig.text(0.005, (pos.y0 + pos.y1) / 2.0, row_label, rotation=90,
                 va="center", ha="center", fontsize=12)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIG_DIR / f"{FIG_STEM_DELTA}.svg"
    pdf_path = FIG_DIR / f"{FIG_STEM_DELTA}.pdf"
    png_path = FIG_DIR / f"{FIG_STEM_DELTA}.png"

    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    converter = _svg_to_pdf(svg_path, pdf_path)
    print(f"  -> {pdf_path}  (via {converter})")
    print(f"  -> {png_path}")
    print(f"  -> {svg_path}  (intermediate)")


def _plot_combined(res: pd.DataFrame) -> None:
    """Single three-panel figure with shared y-axis and compact shared legends."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.0), sharey=True)

    for i, (class_idx, class_label, _stem, _name) in enumerate(CLASSES):
        summary = lib.per_class_summary(res, class_idx=class_idx)
        _draw_panel(axes[i], summary, class_label, show_ylabel=(i == 0))

    cond_handles = [
        Line2D([], [], marker="o", linestyle="", color=lib.COND_COLORS[c],
               label=lib.COND_LABELS[c])
        for c in lib.COND_ORDER
    ]
    fam_handles = [
        Line2D([], [], marker=FAMILY_MARKERS[f], linestyle="", color="grey",
               label=FAMILY_LABELS[f])
        for f in FAMILY_ORDER
    ]

    # Both legends share one band below the panels: the datasets stack
    # vertically on the left, the model families spread over two columns on
    # the right, which keeps the figure compact and clean.
    fig.legend(
        handles=cond_handles, title="Dataset", loc="upper left", ncol=1,
        bbox_to_anchor=(0.04, 0.28), frameon=False, fontsize=10,
        title_fontsize=10.5, handletextpad=0.6,
    )
    fig.legend(
        handles=fam_handles, title="Model family", loc="upper center", ncol=2,
        bbox_to_anchor=(0.60, 0.28), frameon=False, fontsize=9.5,
        title_fontsize=10.5, columnspacing=1.0, handletextpad=0.6,
    )

    # Thin dashed rule separating the panels (and their x labels) from the
    # legend band.
    fig.add_artist(Line2D(
        [0.01, 0.99], [0.33, 0.33], transform=fig.transFigure,
        color="0.6", linestyle="--", linewidth=0.8,
    ))

    fig.subplots_adjust(bottom=0.44, wspace=0.14, top=0.92)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIG_DIR / f"{FIG_STEM}.svg"
    pdf_path = FIG_DIR / f"{FIG_STEM}.pdf"
    png_path = FIG_DIR / f"{FIG_STEM}.png"

    # SVG keeps every label as a single grouped text element (svg.fonttype ==
    # "none"); the PNG raster preview is produced directly by matplotlib.
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Convert the SVG to the deliverable PDF so labels stay editable as whole
    # strings while the fonts remain embedded.
    converter = _svg_to_pdf(svg_path, pdf_path)
    print(f"  -> {pdf_path}  (via {converter})")
    print(f"  -> {png_path}")
    print(f"  -> {svg_path}  (intermediate)")


def _fmt_p(p: float) -> str:
    """Format a p-value as a LaTeX scientific notation string."""
    if p == 0:
        return "$<10^{-300}$"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10.0 ** exp)
    return f"${mant:.1f}\\times10^{{{exp}}}$"


def _write_integrated_snippet(ks_df: pd.DataFrame, acc: dict) -> None:
    """Write the single injectable snippet for the sparsest-class subsection."""
    top = ks_df[~ks_df["feature"].str.startswith("eng_species_")].head(10)

    feat_rows = "\n".join(
        f"    \\texttt{{{r['feature'].replace('_', chr(92) + '_')}}}"
        f" & {r['ks_human_vs_mouse']:.3f} & {_fmt_p(r['p'])} \\\\"
        for _, r in top.iterrows()
    )

    parts = [
        "% =====================================================================",
        "% Per-class precision--recall and species separability",
        "% Injectable snippet for",
        "%   \\subsection{Cross-Species Augmentation Helps the Sparsest Class}",
        "% Generated by scripts/analysis/generate_class_precision_recall.py.",
        "% Requires graphicx + booktabs. Do not edit paper.tex directly;",
        "% \\input this file where appropriate.",
        "% Full per-class metrics: paper/tables/class_metrics_by_condition.csv",
        "% =====================================================================",
        "",
        r"\paragraph{Per-class precision--recall.}",
        "The sparsest class is LoF (15 of 71 human variants, 21.1\\%; see",
        "Table~\\ref{tab:class_distribution}), and it is the class that benefits most",
        "from cross-species augmentation. To separate changes in recall from changes in",
        "precision, Figure~\\ref{fig:class_precision_recall} places every",
        "model--condition pair on the precision--recall plane; all three conditions are",
        "evaluated on the same human holdout, so a point that moves right gains recall",
        "and a point that moves up gains precision. For LoF, mixed training moves",
        "several models up and to the right, improving both recall and precision. For",
        "NnE, by contrast, mouse-only training moves points to the right (higher recall)",
        "rather than up (higher precision), and mixed training does not recover this",
        "gain. GoF, the largest human class, is comparatively stable across conditions.",
        "",
        r"\begin{figure*}[h!tb]",
        r"  \centering",
        f"  \\includegraphics[width=\\textwidth]{{figures/{FIG_STEM}.pdf}}",
        f"  \\caption{{{FIG_CAPTION}}}",
        r"  \label{fig:class_precision_recall}",
        r"\end{figure*}",
        "",
        r"\paragraph{Why the sparsest class benefits but NnE does not.}",
        "The NnE class is not the sparsest human class (26 of 71 variants, 36.6\\%), yet",
        "it is the only class for which mixed training fails to match the best",
        "single-species condition. Two observations explain this. First, NnE is the",
        "majority class in the mouse data (112 of 225, 49.8\\%) but a minority in the",
        "human data, so a higher training prior alone raises NnE recall; the",
        "precision--recall plane (Figure~\\ref{fig:class_precision_recall}, centre)",
        "shows that mouse-only points move right rather than up, i.e.\\ the gain is a",
        "prior/recall effect rather than better NnE discrimination.",
        "",
        "Second, and more fundamentally, the two species are almost perfectly separable",
        "in the feature space. A logistic-regression and a random-forest classifier",
        "trained to predict the species label from the same NoPhysChem features reach",
        "100\\% cross-validated accuracy when the two species-indicator features are",
        f"present, and still {acc['LR_no_species']*100:.1f}\\% (LR) and "
        f"{acc['RF_no_species']*100:.1f}\\% (RF) when they are removed",
        "(Table~\\ref{tab:species_separability}). The features that drive this separation",
        "(Table~\\ref{tab:species_separable_features}) are the same structural and",
        "evolutionary features that carry the NnE signal (relative solvent",
        "accessibility, C$\\beta$ density, aligned position, B-factor, and BLOSUM score).",
        "A pooled model can therefore satisfy the training objective by partitioning the",
        "input space by species and fitting species-specific decision boundaries,",
        "instead of learning a shared NnE concept. This is consistent with the",
        "observation that removing the species indicators does not systematically",
        "improve mixed NnE performance: the separability is encoded in the biological",
        "features themselves, not only in the explicit indicators.",
        "",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \small",
        r"  \caption{Species separability of the NoPhysChem feature space.",
        r"  Cross-validated accuracy (5-fold) of predicting the species label (human",
        r"  vs.\ mouse) from the features, with and without the two explicit",
        r"  species-indicator features. Even without the indicators, species is highly",
        r"  predictable, so a pooled model can partition the input space by species.}",
        r"  \label{tab:species_separability}",
        r"  \begin{tabular}{lrr}",
        r"    \toprule",
        r"    Classifier & With species indicators & Without species indicators \\",
        r"    \midrule",
        f"    Logistic regression & {acc['LR_all']:.3f} & {acc['LR_no_species']:.3f} \\\\",
        f"    Random forest       & {acc['RF_all']:.3f} & {acc['RF_no_species']:.3f} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \small",
        r"  \caption{Top features by human-vs-mouse Kolmogorov--Smirnov statistic",
        r"  (NoPhysChem encoding). The most separable features are structural and",
        r"  evolutionary descriptors that also carry the NnE signal, which is why the",
        r"  species separation cannot be removed by dropping the explicit indicators.}",
        r"  \label{tab:species_separable_features}",
        r"  \begin{tabular}{lrr}",
        r"    \toprule",
        r"    Feature & KS statistic & $p$-value \\",
        r"    \midrule",
        feat_rows,
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ]
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / "sparsest_class_analysis.tex"
    out.write_text("\n".join(parts))
    print(f"  -> {out}")


def main() -> int:
    res = lib.load_results()
    print(f"Loaded {len(res)} result rows from {lib.RESULTS_ROOT}")

    _plot_combined(res)
    _plot_delta_combined(res)

    all_rows = []
    for class_idx, class_label, _stem, _name in CLASSES:
        summary = lib.per_class_summary(res, class_idx=class_idx)
        for _, row in summary.iterrows():
            all_rows.append({
                "class": class_label,
                "model": row["model"],
                "condition": row["condition"],
                "f1": row["f1_mean"],
                "recall": row["recall_mean"],
                "precision": row["precision_mean"],
                "pred_rate": row["pred_rate_mean"],
            })

    csv_path = TABLE_DIR / "class_metrics_by_condition.csv"
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    print(f"  -> {csv_path}")

    data = lib.load_no_physchem_data()
    ks_df, acc = lib.species_separability(data)
    _write_integrated_snippet(ks_df, acc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
