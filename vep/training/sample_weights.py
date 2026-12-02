"""
vep.training.sample_weights — per-fold inverse-frequency weights.

Used only for XGBoost's ``sample_weight`` fit kwarg. LR, SVM-RBF, SVM-Linear,
LightGBM and CatBoost use the constructor-level ``class_weight='balanced'``,
RandomForest uses ``BalancedRandomForestClassifier``, and KNN/MLP/GaussianNB
use a resampling pipeline — so this helper is the whole of XGBoost's
balancing.

Two deliberate constraints:

1. **No global-data fallback.** The helper requires a *per-fold* training
   ``y``; passing the full-dataset labels would leak the test distribution
   into the training weights. ``TestNoDoubleBalancing`` checks that callers
   never do it.
2. **Mean normalisation is a flag, not an assumption.** Weights are scaled to
   mean one by default, which does not change their ratio; the flag exists so
   tests can compare raw and normalised weights.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def inverse_freq_weights(
    y: np.ndarray,
    normalize_to_mean_one: bool = True,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Return sample weights proportional to ``1 / class_freq`` for the given ``y``.

 This is the counterpart to
 the ``inverse_freq_weights``; the math is
    identical, the contract is tightened (per-fold only — see module
    docstring).

    Parameters
    ----------
    y : np.ndarray
        Integer class labels for one CV training fold (shape ``(n_fold_train,)``).
        The caller MUST pass the *training fold's* ``y`` only — passing
 the full dataset's ``y`` is a data-leakage bug (the path
 almost never does this, but the contract makes the
        restriction explicit and unit-tested).
    normalize_to_mean_one : bool, default True
        If True, divide all weights by their mean so the mean weight is
        exactly 1.0.  This is a no-op for relative ratios (Optuna
        maximises a metric, not a loss, so the absolute scale of the
        weights does not matter — but the mean-1 normalisation matches
 the convention and is what XGBoost's docs recommend for
        imbalanced multiclass).
    epsilon : float, default 1e-12
        Numerical floor for the mean to avoid division by zero when
        ``y`` is empty (which should never happen, but we guard
        defensively).

    Returns
    -------
    np.ndarray
        Float64 weight array of the same length as ``y``.  The weight
        for class ``c`` is ``1 / freq(c)`` (raw), or ``(1 / freq(c)) /
        mean_w`` (normalised).

    """
    y = np.asarray(y)
    if y.size == 0:
        raise ValueError(
            "inverse_freq_weights received an empty y array; this is a "
            "caller bug (the per-fold training split is always non-empty)."
        )

    classes, counts = np.unique(y, return_counts=True)
    freq = dict(zip(classes.tolist(), counts.tolist()))

    n = len(y)
    weights = np.zeros(n, dtype=np.float64)
    for c in classes:
        mask = y == c
        # The 1/freq(c) weight is the *raw* inverse frequency.  The
        # majority class (highest freq) gets the smallest weight; the
        # minority class (lowest freq) gets the largest weight.  This is
 # the convention and is what the protocol design expects.
        weights[mask] = 1.0 / freq[int(c)]

    if normalize_to_mean_one:
        # Mean-normalise so the average weight is 1.0.  This is a
        # convention — the relative weight ratio (max/min) is
        # preserved.  For our 3-class dataset with 16.3% / 38.3% / 45.4%
        # class shares, the raw weights are roughly 6.13 / 2.61 / 2.20
        # and the mean-normalised weights are roughly 1.71 / 0.73 / 0.61
        # (max/min ratio ≈ 2.8x, matching the protocol design.0).
        mean_w = max(weights.mean(), epsilon)
        weights = weights / mean_w

    return weights


def make_xgb_fit_kwargs(
    y: np.ndarray,
    normalize_to_mean_one: bool = True,
) -> dict:
    """Return ``{"sample_weight": ...}`` for an XGBoost ``fit`` call.

    Thin wrapper around :func:`inverse_freq_weights` that returns the
    dict shape expected by ``XGBClassifier.fit(sample_weight=...)``.
 Used by the cross-validation path on the XGBoost outer-fold
    final fit and on every inner-CV trial.

    The caller is responsible for passing the *per-fold* ``y``; the
    contract is the same as :func:`inverse_freq_weights`.

    """
    return {"sample_weight": inverse_freq_weights(y, normalize_to_mean_one=normalize_to_mean_one)}
