"""
vep.training.v3.pipelines — ``imblearn.pipeline.Pipeline`` factories for the
v3 class-imbalance strategy.

The v3 per-model strategy table (see ``plans/v3_class_imbalance.md`` §2)
specifies that KNN / MLP / GaussianNB are wrapped in an
``imblearn.pipeline.Pipeline`` with ``RandomOverSampler`` placed BEFORE
the classifier.  This is the v3 fix for the v2 silent-non-weighting bug
(``KNeighborsClassifier.fit`` does not accept ``sample_weight`` in any
released sklearn version, and the AI's report §1 says
``MLPClassifier.fit`` in sklearn 1.8.0 also does not accept it).

Critical invariants these pipelines enforce:

* **Resampling happens inside the CV loop only.**  The
  ``imblearn.pipeline.Pipeline`` is fit on the *training* fold of every
  outer and inner CV split; the ``RandomOverSampler`` step duplicates
  minority-class rows in the *training* fold.  The validation fold is
  never touched by the resampler.
* **One-hot / categorical feature integrity is preserved.**  The
  ``RandomOverSampler`` is a *random* oversampler — it duplicates real
  rows, it does NOT synthesise new ones.  One-hot features stay
  one-hot (no fractional values, no impossible ``0.35
  substitution + 0.65 stop_codon`` rows).
* **Imputer + NaN-safety for KNN.**  The KNN v3 pipeline inherits the
  v2 fix for the "all-NaN column at the inner fold" edge case: a
  median ``SimpleImputer`` followed by a ``FunctionTransformer`` that
  ``nan_to_num``s any leftover NaN to 0.  This is the literal code from
  the v2 ``_knn_with_imputer_factory`` at
  [vep/models/registry.py:178-221](vep/models/registry.py:178).
* **RobustScaler for MLP.**  The MLP v3 pipeline scales features with
  a ``RobustScaler`` (median + IQR), which is robust to the
  out-of-range RSMD / ΔΔG feature columns and is the v2 default for
  scale-required models (see
  [vep/training/cross_validation.py:957-963](vep/training/cross_validation.py:957)).
* **No ``class_weight`` constructor on the inner classifier.**  The
  ``RandomOverSampler`` is the v3 weighting mechanism for these
  models; the inner classifier stays at its default (unweighted)
  setting.  This is the v3 "one weighting mechanism per model"
  invariant (see the AI's report §1).

Version: v3.0.0  (created 2026-06-16; v1 of the v3 subpackage).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

# imblearn is the v3 strategic choice (see the AI's report §2 and §3);
# we import it lazily so a missing imblearn install produces a clear
# error from the v3 cross-validation path, not a confusing ImportError
# from this module's top-level.
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import RandomOverSampler
    IMBLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only if imblearn is missing
    IMBLEARN_AVAILABLE = False
    ImbPipeline = None  # type: ignore[assignment]
    RandomOverSampler = None  # type: ignore[assignment]

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB


def _require_imblearn() -> None:
    """Raise a clear ImportError if imblearn is not installed."""
    if not IMBLEARN_AVAILABLE:
        raise ImportError(
            "imbalanced-learn is not installed; the v3 path requires it for "
            "KNN/MLP/GNB resampling.  Install with:  pip install imbalanced-learn"
        )


def _nan_to_num_safe(X):
    """Replace NaN/Inf with 0 — the v2 NaN-safety hook for KNN."""
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def get_knn_v3_pipeline(
    seed: int,
    n_neighbors: int = 5,
    weights: str = "distance",
    metric: str = "minkowski",
    oversampler: str = "RandomOverSampler",
    sampling_strategy: str = "auto",
) -> "ImbPipeline":
    """Build the v3 KNN pipeline.

    This is the literal code from the AI's report §3, with the v2 NaN-safety
    hooks (imputer + nan_to_num) carried over from
    [vep/models/registry.py:178-221](vep/models/registry.py:178).

    Parameters
    ----------
    seed : int
        Random seed for the ``RandomOverSampler`` (the only stochastic
        step in this Pipeline).  XGBoost / Optuna use their own
        ``random_state``; this ``seed`` is independent of those.
    n_neighbors : int, default 5
        ``n_neighbors`` for the inner ``KNeighborsClassifier``.
    weights : str, default "distance"
        ``weights`` for the inner ``KNeighborsClassifier``
        (``"uniform"`` or ``"distance"``).  Note: this is the
        *prediction-time* distance weighting, not the *training-time*
        sample weighting — the v3 resampling via ``RandomOverSampler``
        is the training-time weighting mechanism.
    metric : str, default "minkowski"
        Distance metric for the inner ``KNeighborsClassifier``
        (``"euclidean"``, ``"manhattan"``, or ``"minkowski"``).
    oversampler : str, default "RandomOverSampler"
        Reserved for future expansion (e.g. "SMOTENC"); only
        ``"RandomOverSampler"`` is implemented in v3.0.0.
    sampling_strategy : str, default "auto"
        ``sampling_strategy`` for the ``RandomOverSampler``.
        ``"auto"`` balances all classes to the majority class count.

    Returns
    -------
    imblearn.pipeline.Pipeline
        A 4-step Pipeline: imputer -> nan_to_num -> oversampler -> KNN.
    """
    _require_imblearn()
    if oversampler != "RandomOverSampler":
        raise NotImplementedError(
            f"oversampler={oversampler!r} is not implemented in v3.0.0; "
            f"only 'RandomOverSampler' is supported."
        )
    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("nan_to_num", FunctionTransformer(_nan_to_num_safe)),
        ("oversampler", RandomOverSampler(sampling_strategy=sampling_strategy, random_state=seed)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            n_jobs=-1,
        )),
    ])


def get_mlp_v3_pipeline(
    seed: int,
    hidden_layer_sizes: Tuple[int, ...] = (16,),
    activation: str = "relu",
    alpha: float = 1e-3,
    learning_rate_init: float = 1e-3,
    batch_size: int = 32,
    max_iter: int = 500,
    validation_fraction: float = 0.1,
    oversampler: str = "RandomOverSampler",
    sampling_strategy: str = "auto",
) -> "ImbPipeline":
    """Build the v3 MLP pipeline.

    The v3 MLP pipeline uses ``RobustScaler`` (median + IQR) for the
    same reason v2 uses it for scale-required models
    ([vep/training/cross_validation.py:957-963](vep/training/cross_validation.py:957)):
    the RSMD / ΔΔG feature columns have heavy tails and ``StandardScaler``
    would let a few outliers distort the per-feature mean.

    The ``early_stopping=True`` + ``validation_fraction=0.1`` settings
    are the v2 default for MLP
    ([vep/models/registry.py:344-359](vep/models/registry.py:344)); the
    10% holdout comes from *inside* the training fold (so the outer
    CV validation fold is still untouched), and the resampler runs
    *before* the train/val split inside the Pipeline.

    Parameters
    ----------
    seed : int
        Random seed for ``RandomOverSampler`` AND ``MLPClassifier`` —
        the same seed is used for both (matches the v2 convention in
        [vep/models/registry.py:354](vep/models/registry.py:354)).
    hidden_layer_sizes : tuple, default (16,)
        Hidden layer sizes for the inner ``MLPClassifier``.
    activation : str, default "relu"
        Activation function for the inner ``MLPClassifier``.
    alpha : float, default 1e-3
        L2 regularisation strength for the inner ``MLPClassifier``.
    learning_rate_init : float, default 1e-3
        Initial learning rate for the inner ``MLPClassifier``.
    batch_size : int, default 32
        Mini-batch size for the inner ``MLPClassifier``.
    max_iter : int, default 500
        Maximum iterations for the inner ``MLPClassifier``.
    validation_fraction : float, default 0.1
        Fraction of the (resampled) training fold to hold out for
        early stopping.
    oversampler : str, default "RandomOverSampler"
        Reserved for future expansion; only ``"RandomOverSampler"`` is
        implemented in v3.0.0.
    sampling_strategy : str, default "auto"
        ``sampling_strategy`` for the ``RandomOverSampler``.

    Returns
    -------
    imblearn.pipeline.Pipeline
        A 3-step Pipeline: scaler -> oversampler -> MLP.
    """
    _require_imblearn()
    if oversampler != "RandomOverSampler":
        raise NotImplementedError(
            f"oversampler={oversampler!r} is not implemented in v3.0.0; "
            f"only 'RandomOverSampler' is supported."
        )
    return ImbPipeline([
        ("scaler", RobustScaler()),
        ("oversampler", RandomOverSampler(sampling_strategy=sampling_strategy, random_state=seed)),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver="adam",
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            batch_size=batch_size,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=validation_fraction,
            random_state=seed,
        )),
    ])


def get_gnb_v3_pipeline(
    seed: int,
    var_smoothing: float = 1e-9,
    oversampler: str = "RandomOverSampler",
    sampling_strategy: str = "auto",
) -> "ImbPipeline":
    """Build the v3 Gaussian Naive Bayes pipeline.

    The v3 GNB pipeline is a 2-step Pipeline: oversampler -> GNB.  No
    scaler (NB is scale-invariant) and no imputer (NB requires no NaN
    in the input — if the curated 306-row dataset has NaN features,
    the v2 ``_route_fit_kwargs_to_pipeline`` path silently drops the
    ``sample_weight``, but the v3 resampling path inherits the v2
    pre-resampling NaN handling: any NaN in the input becomes a
    post-resampling NaN, and ``GaussianNB`` will raise.  In v3 we
    expect no NaN at the input (the v2 E6 NaN regression test passes
    for the ``combined`` encoder — see the README §3.E6 note).

    Parameters
    ----------
    seed : int
        Random seed for the ``RandomOverSampler``.  GaussianNB has no
        ``random_state`` (it's deterministic up to numerical precision).
    var_smoothing : float, default 1e-9
        ``var_smoothing`` for the inner ``GaussianNB``.  v3 default
        matches the v2 default (1e-9); the v2 HP space at
        [vep/models/registry.py:739-743](vep/models/registry.py:739)
        tunes ``var_smoothing`` in [1e-12, 1e-6] for Optuna.
    oversampler : str, default "RandomOverSampler"
        Reserved for future expansion; only ``"RandomOverSampler"`` is
        implemented in v3.0.0.
    sampling_strategy : str, default "auto"
        ``sampling_strategy`` for the ``RandomOverSampler``.

    Returns
    -------
    imblearn.pipeline.Pipeline
        A 2-step Pipeline: oversampler -> GaussianNB.
    """
    _require_imblearn()
    if oversampler != "RandomOverSampler":
        raise NotImplementedError(
            f"oversampler={oversampler!r} is not implemented in v3.0.0; "
            f"only 'RandomOverSampler' is supported."
        )
    return ImbPipeline([
        ("oversampler", RandomOverSampler(sampling_strategy=sampling_strategy, random_state=seed)),
        ("classifier", GaussianNB(var_smoothing=var_smoothing)),
    ])
