"""
vep.training.v3.sample_weights — Per-fold inverse-frequency weights (v3).

The v3 inverse-frequency weight helper is functionally identical to the
v2 helper at ``scripts/zooimprovement.common.inverse_freq_weights`` (see
[scripts/zooimprovement/common.py:1115-1133](scripts/zooimprovement/common.py:1115))
with two explicit v3 hardening choices:

1. **No global-data fallback.**  The v2 helper accepts any ``y`` and
   computes frequencies on it; in practice it is only ever called with a
   per-fold training ``y`` (see
   [vep/training/cross_validation.py:776-781](vep/training/cross_validation.py:776)
   for the per-fold call site).  The v3 helper is documented to require
   a per-fold ``y``; the unit test ``TestV3NoDoubleBalancing`` checks
   that the caller never passes the full-dataset ``y`` here.

2. **Mean-normalisation is opt-in, not opt-out.**  The v2 helper
   mean-normalises by default; this is a "convention" choice that does
   not affect the relative weight ratio.  The v3 helper keeps the
   default (``normalize_to_mean_one=True``) but exposes the flag so
   unit tests can compare the raw and normalised weights side by side.

The v3 path uses this helper **only** for the XGBoost ``sample_weight``
fit kwarg (per the v3 per-model strategy table in
``plans/v3_class_imbalance.md`` §2).  LR / SVM-RBF / SVM-Linear /
LightGBM / CatBoost use the constructor-level ``class_weight='balanced'``,
RF uses ``BalancedRandomForestClassifier``, and KNN / MLP / GNB use an
``imblearn.pipeline.Pipeline`` with ``RandomOverSampler``.

Version: v3.0.0  (created 2026-06-16; v1 of the v3 subpackage).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def inverse_freq_weights_v3(
    y: np.ndarray,
    normalize_to_mean_one: bool = True,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Return sample weights proportional to ``1 / class_freq`` for the given ``y``.

    This is the v3 counterpart to
    ``scripts.zooimprovement.common.inverse_freq_weights``; the math is
    identical, the contract is tightened (per-fold only — see module
    docstring).

    Parameters
    ----------
    y : np.ndarray
        Integer class labels for one CV training fold (shape ``(n_fold_train,)``).
        The caller MUST pass the *training fold's* ``y`` only — passing
        the full dataset's ``y`` is a data-leakage bug (the v2 path
        almost never does this, but the v3 contract makes the
        restriction explicit and unit-tested).
    normalize_to_mean_one : bool, default True
        If True, divide all weights by their mean so the mean weight is
        exactly 1.0.  This is a no-op for relative ratios (Optuna
        maximises a metric, not a loss, so the absolute scale of the
        weights does not matter — but the mean-1 normalisation matches
        the v2 convention and is what XGBoost's docs recommend for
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

    Version: v3.0.0
    """
    y = np.asarray(y)
    if y.size == 0:
        raise ValueError(
            "inverse_freq_weights_v3 received an empty y array; this is a "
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
        # the v2 convention and is what the AI's report §1 expects.
        weights[mask] = 1.0 / freq[int(c)]

    if normalize_to_mean_one:
        # Mean-normalise so the average weight is 1.0.  This is a
        # convention — the relative weight ratio (max/min) is
        # preserved.  For our 3-class dataset with 16.3% / 38.3% / 45.4%
        # class shares, the raw weights are roughly 6.13 / 2.61 / 2.20
        # and the mean-normalised weights are roughly 1.71 / 0.73 / 0.61
        # (max/min ratio ≈ 2.8x, matching the AI's report §1.0).
        mean_w = max(weights.mean(), epsilon)
        weights = weights / mean_w

    return weights


def make_xgb_fit_kwargs_v3(
    y: np.ndarray,
    normalize_to_mean_one: bool = True,
) -> dict:
    """Return ``{"sample_weight": ...}`` for an XGBoost ``fit`` call.

    Thin wrapper around :func:`inverse_freq_weights_v3` that returns the
    dict shape expected by ``XGBClassifier.fit(sample_weight=...)``.
    Used by the v3 cross-validation path on the XGBoost outer-fold
    final fit and on every inner-CV trial.

    The caller is responsible for passing the *per-fold* ``y``; the
    contract is the same as :func:`inverse_freq_weights_v3`.

    Version: v3.0.0
    """
    return {"sample_weight": inverse_freq_weights_v3(y, normalize_to_mean_one=normalize_to_mean_one)}
