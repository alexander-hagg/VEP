#!/usr/bin/env python3
"""Generate simple 2D decision-boundary visual explainers for common ML models.

This script produces clean, publication-style 2D plots for ten machine-learning
models. All nine classifiers are trained on the *same* synthetic 2D dataset
(``make_moons``) so their decision boundaries can be compared directly on an
identical input space. Linear Regression is kept separate because it solves a
different task (regression, not classification):

    * Linear Regression          -> linear regression data (fit line)
    * SVM (Linear Kernel)        -> make_moons (shared classification data)
    * SVM (RBF Kernel)           -> make_moons (shared classification data)
    * K-Nearest Neighbors        -> make_moons (shared classification data)
    * Gaussian Naive Bayes       -> make_moons (shared classification data)
    * Multilayer Perceptron      -> make_moons (shared classification data)
    * Random Forest              -> make_moons (shared classification data)
    * LightGBM / XGBoost / CatBoost -> make_moons (shared classification data)

Using one shared dataset makes the models directly comparable: it reveals how a
linear SVM draws a single straight split, how the RBF SVM curves it, how KNN
produces jagged island-like regions, and how the tree-based/boosting methods
carve out boxy, hierarchical regions.

Each figure shows the data points (colored by class), the learned decision
boundary (filled contour), and a title naming the model. In addition, every
model gets a schematic *architecture diagram* (a visual "how the model works"
drawing) and a plain-text summary file with a one-line explanation plus
strengths and weaknesses. All outputs are written to
``scripts/figures/ml_explainers/`` as PNG (and PDF, optional).

LightGBM, XGBoost and CatBoost are optional: if any of them is not installed,
their import is wrapped in a try/except and the model is skipped with a
printed warning so the script still runs for all remaining models.

Usage:
    python scripts/ml_visual_explainers.py            # PNG figures
    python scripts/ml_visual_explainers.py --pdf      # PNG + PDF figures
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyBboxPatch
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

# LightGBM 4.x emits a spurious "feature names" warning when predicting on
# plain numpy arrays; it is harmless for this explainer script.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
)

# ---------------------------------------------------------------------------
# Optional boosting libraries (handled gracefully if missing).
# ---------------------------------------------------------------------------
try:
    from lightgbm import LGBMClassifier

    _HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover
    _HAS_LIGHTGBM = False

try:
    from xgboost import XGBClassifier

    _HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    _HAS_XGBOOST = False

try:
    from catboost import CatBoostClassifier

    _HAS_CATBOOST = True
except ImportError:  # pragma: no cover
    _HAS_CATBOOST = False


# ---------------------------------------------------------------------------
# Global styling constants (shared, minimal, consistent visual style).
# ---------------------------------------------------------------------------
RANDOM_STATE = 5142
N_SAMPLES = 100

CMAP_DATA = ListedColormap(["#1f77b4", "#d62728"])  # blue / red data points
CMAP_BOUNDARY = ListedColormap(["#c6dcef", "#f5c6c6"])  # light filled regions
CONTOUR_COLOR = "#555555"  # dark gray boundary line
POINT_EDGE_COLOR = "#ffffff"  # white edge around data points
POINT_EDGE_WIDTH = 0.4
POINT_SIZE = 22
ALPHA = 0.85

FIGURE_DIR = Path(__file__).resolve().parent / "figures" / "ml_explainers"

PALETTE = {
    "class0": "#1f77b4",
    "class1": "#d62728",
    "reg_line": "#d62728",
    "reg_point": "#1f77b4",
    "boundary_fill0": "#c6dcef",
    "boundary_fill1": "#f5c6c6",
    "boundary_line": "#555555",
}

# One-line explanation, strengths and weaknesses for every model. Used both for
# the plain-text summary file and (explanation) for the architecture diagrams.
MODEL_INFO = {
    "Linear Regression": {
        "explanation": "Fits a straight line y = w*x + b that minimizes the sum of squared vertical distances to the data points.",
        "strengths": [
            "Extremely fast to train and interpret",
            "Works well when the relationship is roughly linear",
            "Coefficients directly show feature importance",
        ],
        "weaknesses": [
            "Cannot capture non-linear relationships",
            "Sensitive to outliers",
            "Assumes independence and linearity of features",
        ],
    },
    "SVM (Linear Kernel)": {
        "explanation": "Finds the straight line (hyperplane) that separates the two classes with the largest possible margin.",
        "strengths": [
            "Effective in high-dimensional spaces",
            "Robust to overfitting when data is separable",
            "Memory efficient (only support vectors matter)",
        ],
        "weaknesses": [
            "Fails on non-linearly separable data",
            "Sensitive to outliers near the margin",
            "No probability estimates by default",
        ],
    },
    "SVM (RBF Kernel)": {
        "explanation": "Maps data into a higher-dimensional space via the radial basis function kernel, then finds a separating hyperplane there — yielding curved boundaries in the original space.",
        "strengths": [
            "Handles non-linear decision boundaries well",
            "Works with a single tunable gamma parameter",
            "Good generalization on moderate-size data",
        ],
        "weaknesses": [
            "Slow to train on large datasets",
            "Sensitive to hyperparameter (C, gamma) choice",
            "Hard to interpret the learned boundary",
        ],
    },
    "K-Nearest Neighbors": {
        "explanation": "Classifies a new point by majority vote of its k nearest training neighbors — no explicit model is learned.",
        "strengths": [
            "No training phase (lazy learner)",
            "Naturally handles multi-class problems",
            "Can model arbitrarily complex boundaries",
        ],
        "weaknesses": [
            "Prediction is slow on large datasets",
            "Sensitive to irrelevant features and scaling",
            "Curse of dimensionality degrades performance",
        ],
    },
    "Gaussian Naive Bayes": {
        "explanation": "Assumes each class follows a Gaussian distribution per feature and combines them with Bayes' rule, assuming features are independent.",
        "strengths": [
            "Very fast to train and predict",
            "Works well with small datasets",
            "Gives natural probability estimates",
        ],
        "weaknesses": [
            "Independence assumption is often violated",
            "Sensitive to correlated features",
            "Boundaries are quadratic and may be too simple",
        ],
    },
    "Multilayer Perceptron": {
        "explanation": "A fully connected feed-forward neural network: input features pass through hidden layers of weighted sums + non-linear activations to produce the output.",
        "strengths": [
            "Universal function approximator",
            "Learns complex non-linear patterns",
            "Can be extended to deep architectures",
        ],
        "weaknesses": [
            "Requires careful tuning and scaling",
            "Prone to overfitting without regularization",
            "Slow to train and hard to interpret",
        ],
    },
    "Random Forest": {
        "explanation": "Builds many decision trees on random data/feature subsets and averages their votes, reducing variance and overfitting.",
        "strengths": [
            "Robust to overfitting and outliers",
            "Handles non-linear and high-dimensional data",
            "Provides feature importance scores",
        ],
        "weaknesses": [
            "Less interpretable than a single tree",
            "Slow to predict with many trees",
            "Can overfit noisy labels",
        ],
    },
    "LightGBM": {
        "explanation": "A gradient-boosting framework that grows trees leaf-wise and uses histogram-based binning for very fast training on large data.",
        "strengths": [
            "Very fast and memory efficient",
            "Excellent accuracy on tabular data",
            "Handles categorical features natively",
        ],
        "weaknesses": [
            "Can overfit small datasets",
            "Leaf-wise growth can be unstable with noise",
            "Many hyperparameters to tune",
        ],
    },
    "XGBoost": {
        "explanation": "A gradient-boosting implementation with regularized tree learning, second-order optimization, and built-in handling of missing values.",
        "strengths": [
            "State-of-the-art accuracy on tabular data",
            "Built-in regularization reduces overfitting",
            "Handles missing values and sparse data",
        ],
        "weaknesses": [
            "Slower than LightGBM on very large data",
            "Many hyperparameters to tune",
            "Less interpretable than single trees",
        ],
    },
    "CatBoost": {
        "explanation": "A gradient-boosting library that uses ordered target statistics to handle categorical features natively and reduce prediction shift.",
        "strengths": [
            "Best-in-class categorical feature handling",
            "Less sensitive to hyperparameter choice",
            "Produces good results with default settings",
        ],
        "weaknesses": [
            "Slower training than LightGBM on some data",
            "Higher memory usage",
            "Less common in some ecosystems",
        ],
    },
}


# ---------------------------------------------------------------------------
# Synthetic dataset generation.
# ---------------------------------------------------------------------------
def make_regression_data(n_samples: int = 30, seed: int = RANDOM_STATE) -> tuple:
    """Return a simple 1-feature linear regression dataset (X, y)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, n_samples)
    y = 1.5 * x - 0.8 + rng.normal(0.0, 0.6, n_samples)
    return x.reshape(-1, 1), y


def load_classification_data() -> dict:
    """Return the single shared classification dataset (make_moons).

    All classifiers are trained on this *same* dataset so their decision
    boundaries can be compared directly on an identical input space.
    """
    moons_X, moons_y = make_moons(
        n_samples=N_SAMPLES, noise=0.25, random_state=RANDOM_STATE
    )
    return {"moons": (moons_X, moons_y)}


# ---------------------------------------------------------------------------
# Plotting helpers.
# ---------------------------------------------------------------------------
def plot_decision_boundary(ax, model, X, y, title: str) -> None:
    """Plot a classifier's decision boundary plus the training points on ``ax``."""
    h = 0.05
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h),
    )
    # Classify every grid point.
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(
        xx,
        yy,
        Z,
        alpha=0.6,
        cmap=CMAP_BOUNDARY,
        levels=[-0.5, 0.5, 1.5],
    )
    ax.contour(xx, yy, Z, levels=[0.5], colors=CONTOUR_COLOR, linewidths=1.2)
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        cmap=CMAP_DATA,
        edgecolors=POINT_EDGE_COLOR,
        linewidths=POINT_EDGE_WIDTH,
        s=POINT_SIZE,
        alpha=ALPHA,
    )
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title(title, fontsize=11)


def plot_regression(ax, model, X, y, title: str) -> None:
    """Plot a linear-regression line plus the raw data points on ``ax``."""
    x_line = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 200).reshape(-1, 1)
    y_pred = model.predict(x_line)

    ax.scatter(
        X[:, 0],
        y,
        c=PALETTE["reg_point"],
        edgecolors=POINT_EDGE_COLOR,
        linewidths=POINT_EDGE_WIDTH,
        s=POINT_SIZE,
        alpha=ALPHA,
        label="Data",
    )
    ax.plot(
        x_line,
        y_pred,
        color=PALETTE["reg_line"],
        linewidth=2.2,
        label="Fit line",
    )
    ax.set_xlim(x_line.min(), x_line.max())
    ax.set_ylim(y.min() - 1.0, y.max() + 1.0)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Target")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="best", frameon=False, fontsize=9)


# ---------------------------------------------------------------------------
# Architecture-diagram drawing helpers.
# ---------------------------------------------------------------------------
def _draw_box(ax, x, y, w, h, text, fc="#e8e8f0", ec="#4c4c4c", fontsize=8, weight="normal"):
    """Draw a rounded box with centered text at (x, y) [box center]."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=fc,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        weight=weight,
        zorder=4,
    )


def _draw_arrow(ax, x1, y1, x2, y2, color="#4c4c4c"):
    """Draw a simple straight arrow between two points."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=0, shrinkB=0),
    )


def _draw_mlp_architecture(ax, title: str) -> None:
    """Draw a small fully-connected neural-network diagram."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    layers = [
        (1.5, ["x1", "x2"]),  # input
        (5.0, ["h1", "h2", "h3", "h4"]),  # hidden
        (8.5, ["y"]),  # output
    ]
    positions = {}
    for x, names in layers:
        n = len(names)
        ys = np.linspace(2.5, 7.5, n)
        for name, y in zip(names, ys):
            positions[name] = (x, y)
            _draw_box(ax, x, y, 1.1, 0.7, name, fc="#dbe9f6", ec="#2c6f9e")

    # connect every input to every hidden, every hidden to output
    for in_name in layers[0][1]:
        for h_name in layers[1][1]:
            _draw_arrow(ax, *positions[in_name], *positions[h_name], color="#9db8d2")
    for h_name in layers[1][1]:
        _draw_arrow(ax, *positions[h_name], *positions["y"], color="#9db8d2")

    ax.text(
        5.0,
        1.2,
        "Fully connected: each neuron = weighted sum + non-linear activation",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
    )


def _draw_tree_architecture(ax, title: str, variant: str = "single") -> None:
    """Draw a decision-tree (or forest/boosting) schematic.

    ``variant`` selects a distinct visual per model family:
        "single"  -> one decision tree (recursive splits)
        "forest"  -> Random Forest: many independent trees, majority vote
        "lgbm"    -> LightGBM: leaf-wise growth, one tree with many leaves
        "xgb"     -> XGBoost: sequential boosting, trees correct residuals
        "cat"     -> CatBoost: symmetric (oblivious) trees, ordered statistics
    """
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    if variant == "single":
        # single decision tree
        _draw_box(ax, 5.0, 8.2, 3.0, 1.0, "Feature < threshold?", fc="#fde8d0", ec="#c97b2e")
        _draw_box(ax, 2.5, 5.0, 2.2, 1.0, "yes → class A", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 7.5, 5.0, 2.2, 1.0, "no → class B", fc="#dbe9f6", ec="#2c6f9e")
        _draw_arrow(ax, 5.0, 7.7, 2.5, 5.5)
        _draw_arrow(ax, 5.0, 7.7, 7.5, 5.5)
        ax.text(
            5.0,
            1.2,
            "Recursively split on features to separate classes",
            ha="center",
            va="center",
            fontsize=8,
            color="#555555",
        )
    elif variant == "forest":
        # Random Forest: many independent trees (bagging) -> majority vote
        n_trees = 5
        for i in range(n_trees):
            x = 1.5 + i * (8.0 / max(n_trees - 1, 1))
            _draw_box(ax, x, 6.5, 1.4, 1.0, f"Tree {i+1}", fc="#fde8d0", ec="#c97b2e")
        _draw_box(ax, 5.0, 3.0, 3.0, 1.0, "Majority vote", fc="#dbe9f6", ec="#2c6f9e")
        for i in range(n_trees):
            x = 1.5 + i * (8.0 / max(n_trees - 1, 1))
            _draw_arrow(ax, x, 6.0, 5.0, 3.5)
        ax.text(
            5.0,
            1.2,
            "Independent trees (bagging) → majority vote",
            ha="center",
            va="center",
            fontsize=8,
            color="#555555",
        )
    elif variant == "lgbm":
        # LightGBM: leaf-wise growth — one tree, many leaves at same depth
        _draw_box(ax, 5.0, 8.2, 3.0, 1.0, "Root split", fc="#fde8d0", ec="#c97b2e")
        _draw_box(ax, 2.5, 5.5, 2.0, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 7.5, 5.5, 2.0, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 1.5, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 4.0, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 6.0, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 8.5, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_arrow(ax, 5.0, 7.7, 2.5, 6.0)
        _draw_arrow(ax, 5.0, 7.7, 7.5, 6.0)
        _draw_arrow(ax, 2.5, 5.0, 1.5, 3.0)
        _draw_arrow(ax, 2.5, 5.0, 4.0, 3.0)
        _draw_arrow(ax, 7.5, 5.0, 6.0, 3.0)
        _draw_arrow(ax, 7.5, 5.0, 8.5, 3.0)
        ax.text(
            5.0,
            1.2,
            "Leaf-wise growth: split the leaf with the largest loss reduction",
            ha="center",
            va="center",
            fontsize=8,
            color="#555555",
        )
    elif variant == "xgb":
        # XGBoost: sequential boosting — each tree corrects the previous residual
        n_trees = 4
        for i in range(n_trees):
            x = 1.5 + i * (8.0 / max(n_trees - 1, 1))
            _draw_box(ax, x, 6.5, 1.4, 1.0, f"Tree {i+1}", fc="#fde8d0", ec="#c97b2e")
        _draw_box(ax, 5.0, 3.0, 3.0, 1.0, "Sum of trees", fc="#dbe9f6", ec="#2c6f9e")
        for i in range(n_trees):
            x = 1.5 + i * (8.0 / max(n_trees - 1, 1))
            _draw_arrow(ax, x, 6.0, 5.0, 3.5)
        # residual feedback arrow
        ax.annotate(
            "",
            xy=(1.5, 6.0),
            xytext=(5.0, 3.5),
            arrowprops=dict(arrowstyle="-|>", color="#c97b2e", lw=1.4, connectionstyle="arc3,rad=-0.3"),
        )
        ax.text(
            5.0,
            1.2,
            "Sequential: each tree fits the residual of the previous ones",
            ha="center",
            va="center",
            fontsize=8,
            color="#555555",
        )
    elif variant == "cat":
        # CatBoost: symmetric (oblivious) trees — same split at each level
        _draw_box(ax, 5.0, 8.2, 3.0, 1.0, "Split 1", fc="#fde8d0", ec="#c97b2e")
        _draw_box(ax, 2.5, 5.5, 2.0, 1.0, "Split 2", fc="#fde8d0", ec="#c97b2e")
        _draw_box(ax, 7.5, 5.5, 2.0, 1.0, "Split 2", fc="#fde8d0", ec="#c97b2e")
        _draw_box(ax, 1.5, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 4.0, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 6.0, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_box(ax, 8.5, 2.5, 1.6, 1.0, "Leaf", fc="#dbe9f6", ec="#2c6f9e")
        _draw_arrow(ax, 5.0, 7.7, 2.5, 6.0)
        _draw_arrow(ax, 5.0, 7.7, 7.5, 6.0)
        _draw_arrow(ax, 2.5, 5.0, 1.5, 3.0)
        _draw_arrow(ax, 2.5, 5.0, 4.0, 3.0)
        _draw_arrow(ax, 7.5, 5.0, 6.0, 3.0)
        _draw_arrow(ax, 7.5, 5.0, 8.5, 3.0)
        ax.text(
            5.0,
            1.2,
            "Symmetric trees + ordered target statistics for categorical features",
            ha="center",
            va="center",
            fontsize=8,
            color="#555555",
        )


def _draw_svm_architecture(ax, title: str, kernel: str = "linear") -> None:
    """Draw an SVM schematic: points + separating hyperplane (linear or curved).

    Blue class sits top-left, red class bottom-right; the boundary must run
    between them (positive slope for the linear case) so it separates rather
    than connects the two clusters.
    """
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    # two class clusters: blue top-left, red bottom-right
    blue_x = [2.0, 2.5, 1.5, 3.0, 2.2]
    blue_y = [6.5, 7.2, 5.8, 6.0, 7.8]
    red_x = [7.5, 8.0, 7.0, 8.5, 7.8]
    red_y = [3.5, 4.2, 2.8, 3.0, 4.8]
    ax.scatter(blue_x, blue_y, c="#1f77b4", s=60, zorder=3)
    ax.scatter(red_x, red_y, c="#d62728", s=60, zorder=3)

    if kernel == "linear":
        # Separating line with POSITIVE slope: bottom-left -> top-right,
        # passing between the top-left (blue) and bottom-right (red) clusters.
        ax.plot([2.0, 8.0], [3.0, 7.0], color="#2c6f9e", lw=2.0, zorder=2)
        # parallel dashed margin lines
        ax.plot([2.0, 8.0], [3.8, 7.8], color="#2c6f9e", lw=1.2, ls="--", zorder=2)
        ax.plot([2.0, 8.0], [2.2, 6.2], color="#2c6f9e", lw=1.2, ls="--", zorder=2)
        # highlight the two support vectors (closest points to the line)
        ax.scatter([3.0], [6.0], c="#1f77b4", s=60, edgecolors="#000000", linewidths=1.5, zorder=4)
        ax.scatter([7.8], [4.8], c="#d62728", s=60, edgecolors="#000000", linewidths=1.5, zorder=4)
        ax.text(5.0, 8.6, "max-margin hyperplane", ha="center", fontsize=8, color="#2c6f9e")
    else:
        # Curved RBF boundary: gentle S-curve that stays below the blue
        # cluster on the left and above the red cluster on the right.
        xs = np.linspace(1.5, 8.5, 100)
        ys = 3.0 + 0.5 * (xs - 1.5) + 0.8 * np.sin((xs - 1.5) * 0.8)
        ax.plot(xs, ys, color="#2c6f9e", lw=2.0, zorder=2)
        ax.text(5.0, 8.6, "curved boundary (RBF kernel)", ha="center", fontsize=8, color="#2c6f9e")

    ax.text(
        5.0,
        1.2,
        "Separate classes with the widest possible margin",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
    )


def _draw_knn_architecture(ax, title: str) -> None:
    """Draw a KNN schematic: query point + its k nearest neighbors."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    ax.scatter([2.0, 2.5, 1.5, 3.0, 2.2], [6.5, 7.2, 5.8, 6.0, 7.8], c="#1f77b4", s=60, zorder=3)
    ax.scatter([7.5, 8.0, 7.0, 8.5, 7.8], [3.5, 4.2, 2.8, 3.0, 4.8], c="#d62728", s=60, zorder=3)
    # query point
    ax.scatter([5.0], [5.0], c="#2c6f9e", s=120, marker="*", zorder=4)
    # circle around query
    circle = Circle((5.0, 5.0), 2.2, fill=False, ec="#2c6f9e", lw=1.5, zorder=2)
    ax.add_patch(circle)
    ax.text(5.0, 8.6, "query point", ha="center", fontsize=8, color="#2c6f9e")
    ax.text(
        5.0,
        1.2,
        "Classify by majority vote of the k nearest neighbors",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
    )


def _draw_nb_architecture(ax, title: str) -> None:
    """Draw a Gaussian Naive Bayes schematic: two Gaussian bells per class."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    xs = np.linspace(1.0, 9.0, 200)
    g1 = np.exp(-((xs - 3.0) ** 2) / (2 * 0.8**2))
    g2 = np.exp(-((xs - 7.0) ** 2) / (2 * 0.8**2))
    ax.plot(xs, 2.0 + 5.0 * g1, color="#1f77b4", lw=2.0)
    ax.plot(xs, 2.0 + 5.0 * g2, color="#d62728", lw=2.0)
    ax.fill_between(xs, 2.0, 2.0 + 5.0 * g1, color="#1f77b4", alpha=0.25)
    ax.fill_between(xs, 2.0, 2.0 + 5.0 * g2, color="#d62728", alpha=0.25)
    ax.text(3.0, 8.6, "P(x | class A)", ha="center", fontsize=8, color="#1f77b4")
    ax.text(7.0, 8.6, "P(x | class B)", ha="center", fontsize=8, color="#d62728")
    ax.text(
        5.0,
        1.2,
        "Pick the class with the highest posterior probability (Bayes' rule)",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
    )


def _draw_regression_architecture(ax, title: str) -> None:
    """Draw a linear-regression schematic: points + fitted line + residuals."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    xs = np.linspace(1.5, 8.5, 8)
    ys = 2.0 + 0.7 * (xs - 1.5) + np.array([0.4, -0.3, 0.6, -0.5, 0.3, -0.2, 0.5, -0.4])
    ax.scatter(xs, ys, c="#1f77b4", s=60, zorder=3)
    line_x = np.linspace(1.0, 9.0, 100)
    line_y = 1.8 + 0.7 * (line_x - 1.5)
    ax.plot(line_x, line_y, color="#d62728", lw=2.0, zorder=2)
    # residual lines
    for x, y in zip(xs, ys):
        ax.plot([x, x], [y, 1.8 + 0.7 * (x - 1.5)], color="#9db8d2", lw=1.0, zorder=1)
    ax.text(5.0, 8.6, "y = w·x + b", ha="center", fontsize=10, color="#d62728")
    ax.text(
        5.0,
        1.2,
        "Minimize the sum of squared residuals (vertical distances)",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
    )


def draw_architecture(ax, name: str) -> None:
    """Draw the architecture schematic for a single model onto ``ax``."""
    if name == "Linear Regression":
        _draw_regression_architecture(ax, name)
    elif name == "SVM (Linear Kernel)":
        _draw_svm_architecture(ax, name, kernel="linear")
    elif name == "SVM (RBF Kernel)":
        _draw_svm_architecture(ax, name, kernel="rbf")
    elif name == "K-Nearest Neighbors":
        _draw_knn_architecture(ax, name)
    elif name == "Gaussian Naive Bayes":
        _draw_nb_architecture(ax, name)
    elif name == "Multilayer Perceptron":
        _draw_mlp_architecture(ax, name)
    elif name == "Random Forest":
        _draw_tree_architecture(ax, name, variant="forest")
    elif name == "LightGBM":
        _draw_tree_architecture(ax, name, variant="lgbm")
    elif name == "XGBoost":
        _draw_tree_architecture(ax, name, variant="xgb")
    elif name == "CatBoost":
        _draw_tree_architecture(ax, name, variant="cat")
    else:
        _draw_box(ax, 5.0, 5.0, 6.0, 2.0, name, fc="#e8e8f0", ec="#4c4c4c")


def plot_architecture(name: str) -> None:
    """Create and save the architecture diagram for a single model."""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    draw_architecture(ax, name)
    slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    save_figure(fig, f"{slug}_architecture", include_pdf=False)


def plot_architecture_overview(models: list, include_pdf: bool) -> None:
    """Create and save a combined grid of all architecture diagrams."""
    n_models = len(models)
    if n_models == 0:
        print("[warning] No models were available to plot.")
        return

    ncols = 3
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, _model, _key, _is_clf) in zip(axes, models):
        draw_architecture(ax, name)

    for ax in axes[n_models:]:
        ax.set_visible(False)

    fig.suptitle("Machine-Learning Model Architectures", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_figure(fig, "overview_architectures", include_pdf)


def write_summary_file(models: list, skipped: list) -> None:
    """Write a plain-text summary with one-line explanation, strengths, weaknesses."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURE_DIR / "model_summaries.txt"
    lines = []
    lines.append("=" * 72)
    lines.append("ML MODEL SUMMARIES — one-line explanation, strengths, weaknesses")
    lines.append("=" * 72)
    lines.append("")
    for name, _model, _key, _is_clf in models:
        info = MODEL_INFO.get(name)
        if info is None:
            continue
        lines.append(f"### {name}")
        lines.append(f"Explanation: {info['explanation']}")
        lines.append("Strengths:")
        for s in info["strengths"]:
            lines.append(f"  - {s}")
        lines.append("Weaknesses:")
        for w in info["weaknesses"]:
            lines.append(f"  - {w}")
        lines.append("")
    if skipped:
        lines.append("Skipped (missing optional dependency):")
        for name in skipped:
            lines.append(f"  - {name}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"    saved {out_path.name}")


def save_figure(fig, filename: str, include_pdf: bool) -> None:
    """Save a figure as PNG (and PDF when requested) into FIGURE_DIR."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURE_DIR / f"{filename}.png"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    if include_pdf:
        fig.savefig(FIGURE_DIR / f"{filename}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"    saved {png_path.name}")


# ---------------------------------------------------------------------------
# Main workflow.
# ---------------------------------------------------------------------------
def build_models() -> tuple:
    """Return (models, skipped) where models is a list of
    (name, model, dataset-key, is_classifier) tuples and skipped lists the
    boosting libraries that were unavailable."""
    models = [
        ("Linear Regression", LinearRegression(), "regression", False),
        ("SVM (Linear Kernel)", SVC(kernel="linear", C=1.0), "moons", True),
        ("SVM (RBF Kernel)", SVC(kernel="rbf", C=1.0, gamma=0.7), "moons", True),
        ("K-Nearest Neighbors", KNeighborsClassifier(n_neighbors=15), "moons", True),
        ("Gaussian Naive Bayes", GaussianNB(), "moons", True),
        (
            "Multilayer Perceptron",
            MLPClassifier(
                hidden_layer_sizes=(100,),
                activation="relu",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            "moons",
            True,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100, max_depth=5, random_state=RANDOM_STATE
            ),
            "moons",
            True,
        ),
    ]

    skipped = []

    if _HAS_LIGHTGBM:
        models.append(
            (
                "LightGBM",
                LGBMClassifier(
                    n_estimators=100,
                    max_depth=4,
                    verbose=-1,
                    random_state=RANDOM_STATE,
                ),
                "moons",
                True,
            )
        )
    else:
        skipped.append("LightGBM")
        print("[warning] LightGBM not installed -> skipping LightGBM model")

    if _HAS_XGBOOST:
        models.append(
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                ),
                "moons",
                True,
            )
        )
    else:
        skipped.append("XGBoost")
        print("[warning] XGBoost not installed -> skipping XGBoost model")

    if _HAS_CATBOOST:
        models.append(
            (
                "CatBoost",
                CatBoostClassifier(
                    iterations=100,
                    depth=4,
                    verbose=0,
                    random_state=RANDOM_STATE,
                ),
                "moons",
                True,
            )
        )
    else:
        skipped.append("CatBoost")
        print("[warning] CatBoost not installed -> skipping CatBoost model")

    return models, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Also save each figure in PDF format alongside PNG.",
    )
    args = parser.parse_args()

    print(f"Output directory: {FIGURE_DIR}")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    datasets = load_classification_data()
    reg_X, reg_y = make_regression_data()

    models, skipped = build_models()
    plotted = []

    # -- 1) Individual per-model figures -----------------------------------
    for name, model, dataset_key, is_classifier in models:
        if not is_classifier:
            model.fit(reg_X, reg_y)
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            plot_regression(ax, model, reg_X, reg_y, name)
            slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            save_figure(fig, slug, args.pdf)
            plotted.append(name)
            continue

        X, y = datasets[dataset_key]
        model.fit(X, y)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        plot_decision_boundary(ax, model, X, y, name)
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        save_figure(fig, slug, args.pdf)
        plotted.append(name)

    # -- 1b) Architecture diagrams for every model --------------------------
    print("\nGenerating architecture diagrams ...")
    for name, _model, _key, _is_clf in models:
        plot_architecture(name)
    plot_architecture_overview(models, args.pdf)

    # -- 1c) Plain-text summary file (explanation / strengths / weaknesses) --
    print("\nWriting model summary file ...")
    write_summary_file(models, skipped)

    # -- 2) Combined overview figure (grid of all successful models) --------
    n_models = len(models)
    if n_models == 0:
        print("[warning] No models were available to plot.")
        return

    ncols = 3
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, model, dataset_key, is_classifier) in zip(axes, models):
        if not is_classifier:
            model.fit(reg_X, reg_y)
            plot_regression(ax, model, reg_X, reg_y, name)
            continue
        X, y = datasets[dataset_key]
        model.fit(X, y)
        plot_decision_boundary(ax, model, X, y, name)

    for ax in axes[n_models:]:
        ax.set_visible(False)

    fig.suptitle("Machine-Learning Model Decision Boundaries", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_figure(fig, "overview_all_models", args.pdf)

    # -- 3) Summary ----------------------------------------------------------
    print("\n==== Summary ====")
    print(f"Models successfully plotted ({len(plotted)}):")
    for name in plotted:
        print(f"    - {name}")
    if skipped:
        print("Skipped (missing optional dependency):")
        for name in skipped:
            print(f"    - {name}")
    print(f"\nFigures written to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
