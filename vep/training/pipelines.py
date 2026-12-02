"""
vep.training.pipelines — ``imblearn.pipeline.Pipeline`` factories.

KNN, MLP and GaussianNB are wrapped in a pipeline with ``RandomOverSampler``
placed before the classifier. These three need it because their ``fit`` does
not accept ``sample_weight`` in the scikit-learn versions used here, so a
cost-sensitive constructor is not an option.

Invariants these pipelines enforce:

* **Resampling happens inside the CV loop only.** The pipeline is fit on the
  *training* fold of every outer and inner split; the oversampler duplicates
  minority-class rows there and never touches a validation fold.
* **Feature integrity is preserved.** ``RandomOverSampler`` duplicates real
  rows instead of synthesising new ones, so one-hot features stay one-hot —
  no fractional or impossible combinations.
* **Imputer and NaN safety for KNN.** A median ``SimpleImputer`` followed by a
  ``nan_to_num`` transform covers the all-NaN-column case that can appear when
  an inner fold misses a rare category.
* **RobustScaler for MLP.** Median and IQR scaling, which tolerates the
  out-of-range RSMD and ΔΔG feature columns.
* **No ``class_weight`` on the inner classifier.** The oversampler is the
  balancing mechanism for these models; the estimator inside the pipeline
  stays at its default.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

# imblearn is the strategic choice (see the strategy table);
# we import it lazily so a missing imblearn install produces a clear
# error from the cross-validation path, not a confusing ImportError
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
            "imbalanced-learn is not installed; the path requires it for "
            "KNN/MLP/GNB resampling.  Install with:  pip install imbalanced-learn"
        )


def _nan_to_num_safe(X):
    """Replace NaN/Inf with 0 — the NaN-safety hook for KNN."""
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def get_knn_pipeline(
    seed: int,
    n_neighbors: int = 5,
    weights: str = "distance",
    metric: str = "minkowski",
    oversampler: str = "RandomOverSampler",
    sampling_strategy: str = "auto",
) -> "ImbPipeline":
    """Build the KNN pipeline.

    ``k-NN`` cannot take ``sample_weight``, so the training fold is
    rebalanced by oversampling, and a median imputer plus a ``nan_to_num``
    step keep it working when an inner fold has an all-NaN column.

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
        sample weighting — the resampling via ``RandomOverSampler``
        is the training-time weighting mechanism.
    metric : str, default "minkowski"
        Distance metric for the inner ``KNeighborsClassifier``
        (``"euclidean"``, ``"manhattan"``, or ``"minkowski"``).
    oversampler : str, default "RandomOverSampler"
        Reserved for future expansion (e.g. "SMOTENC"); only
        ``"RandomOverSampler"`` is implemented.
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
            f"oversampler={oversampler!r} is not implemented; "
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


def get_mlp_pipeline(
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
    """Build the MLP pipeline.

    The MLP pipeline uses ``RobustScaler`` (median + IQR) for the
    same reason uses it for scale-required models
    ([vep/training/cross_validation.py:957-963](vep/training/cross_validation.py:957)):
    the RSMD / ΔΔG feature columns have heavy tails and ``StandardScaler``
    would let a few outliers distort the per-feature mean.

    The MLP uses ``early_stopping=True`` with ``validation_fraction=0.1``.
    That 10% holdout is carved from *inside* the training fold, so the outer
    CV validation fold is still untouched, and the resampler runs *before*
    the train/validation split inside the pipeline.

    Parameters
    ----------
    seed : int
        Random seed for both ``RandomOverSampler`` and ``MLPClassifier``.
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
        implemented.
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
            f"oversampler={oversampler!r} is not implemented; "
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


def get_gnb_pipeline(
    seed: int,
    var_smoothing: float = 1e-9,
    oversampler: str = "RandomOverSampler",
    sampling_strategy: str = "auto",
) -> "ImbPipeline":
    """Build the Gaussian Naive Bayes pipeline.

    The GNB pipeline is a 2-step Pipeline: oversampler -> GNB. No
    scaler (NB is scale-invariant) and no imputer (NB requires no NaN
    in the input — if the curated 306-row dataset has NaN features,
    the ``_route_fit_kwargs_to_pipeline`` path silently drops the
    ``sample_weight``, but the resampling path inherits the
    pre-resampling NaN handling: any NaN in the input becomes a
    post-resampling NaN, and ``GaussianNB`` will raise. In we
    expect no NaN at the input (the E6 NaN regression test passes
    for the ``combined`` encoder — see the README §3.E6 note).

    Parameters
    ----------
    seed : int
        Random seed for the ``RandomOverSampler``.  GaussianNB has no
        ``random_state`` (it's deterministic up to numerical precision).
    var_smoothing : float, default 1e-9
        ``var_smoothing`` for the inner ``GaussianNB``; scikit-learn's
        default is 1e-9 and the Optuna space tunes it in [1e-12, 1e-6].
    oversampler : str, default "RandomOverSampler"
        Reserved for future expansion; only ``"RandomOverSampler"`` is
        implemented.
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
            f"oversampler={oversampler!r} is not implemented; "
            f"only 'RandomOverSampler' is supported."
        )
    return ImbPipeline([
        ("oversampler", RandomOverSampler(sampling_strategy=sampling_strategy, random_state=seed)),
        ("classifier", GaussianNB(var_smoothing=var_smoothing)),
    ])
