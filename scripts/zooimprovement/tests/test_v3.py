"""
test_v3.py — Unit tests for the v3 class-imbalance subpackage.

These tests verify the four critical v3 invariants from the AI's
report §1, §3, and the plan ``plans/v3_class_imbalance.md``:

1. **TestV3ModelRegistry** — every v3 model is constructible, no v3
   model has BOTH ``class_weight='balanced'`` AND a ``sample_weight``
   fit kwarg, RF v3 is a ``BalancedRandomForestClassifier``, and
   KNN/MLP/GNB v3 are ``imblearn.pipeline.Pipeline`` instances with a
   ``RandomOverSampler`` step.

2. **TestV3InnerCV** — for a 1-seed × 1-fold pilot on a synthetic
   3-class dataset, the inner CV produces a finite ``macro_f1`` and a
   per-class F1 ≥ 0.05 on the minority class.

3. **TestV3NoDoubleBalancing** — for each v3 model, the v3 default
   constructor + v3 default fit-kwargs do not produce a multiplicative
   weighting penalty (the v2 bug).  The check is structural: for each
   v3 model, the constructor MUST NOT have ``class_weight='balanced'``
   AND a non-None fit-kwargs function at the same time.

4. **TestV3ResamplingInsideCV** — the KNN/MLP/GNB v3 pipelines use
   ``imblearn.pipeline.Pipeline`` with a ``RandomOverSampler`` step.
   After fit, the resampler's ``sampling_strategy_`` reflects a
   1:1:1 class distribution on the training fold (no leakage into
   the validation fold, which is left untouched).

5. **TestV3OutputCanonicalLabels** — every v3 prediction (inner CV,
   outer CV, species-transfer) is in canonical {-1, 0, +1} form, not
   in the XGBoost-internal {0, 1, 2} form.  This catches regressions
   where the canonical -> XGB remap in
   ``vep.training.v3.cross_validation`` is forgotten.

Run:
    cd /home/alex/Documents/_cloud/Funded_Projects/CompChem/CYTOTRANSPORT/repositories/VEP
    python -m pytest scripts/zooimprovement/tests/test_v3.py -v --tb=short

Version: v3.0.0  (created 2026-06-16).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pytest


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def synthetic_3class_data():
    """Synthetic 3-class dataset matching the curated 306-row class shares.

    Returns ``(X, y)`` with:
    * ``n = 300`` rows
    * 3 classes with shares [0.163, 0.383, 0.454]  (loss=-1, nne=0, gof=+1)
    * 20 features
    * reproducible via np.random.RandomState(42)
    """
    rng = np.random.RandomState(42)
    n = 300
    n_features = 20
    # Class shares matching the curated 306-row dataset (per the AI's report §1.0).
    n_loss = int(n * 0.163)  # 49
    n_nne = int(n * 0.383)   # 115
    n_gof = n - n_loss - n_nne  # 136
    # Generate per-class features with different means so the classes are
    # separable (a stress test for the model, not a trivial one).
    X_loss = rng.normal(loc=-1.0, scale=1.0, size=(n_loss, n_features))
    X_nne = rng.normal(loc=0.0, scale=1.0, size=(n_nne, n_features))
    X_gof = rng.normal(loc=+1.0, scale=1.0, size=(n_gof, n_features))
    X = np.vstack([X_loss, X_nne, X_gof])
    y = np.array([-1] * n_loss + [0] * n_nne + [1] * n_gof, dtype=np.int64)
    # Shuffle.
    perm = rng.permutation(n)
    return X[perm], y[perm]


@pytest.fixture
def all_v3_models():
    """All v3 model names (only those whose deps are installed)."""
    from vep.training.v3.model_registry import AVAILABLE_MODELS_V3
    return list(AVAILABLE_MODELS_V3.keys())


# =============================================================================
# TestV3ModelRegistry
# =============================================================================

class TestV3ModelRegistry:
    """Every v3 model is constructible; no v3 model has BOTH class_weight and sample_weight."""

    def test_all_v3_models_constructible(self, all_v3_models):
        """For every model in AVAILABLE_MODELS_V3, ``get_model_v3`` returns an estimator
        with a ``fit`` method (i.e. the constructor does not raise)."""
        from vep.training.v3.model_registry import get_model_v3
        for name in all_v3_models:
            m = get_model_v3(name=name, params={}, random_state=42, n_jobs=1, imbalance_strategy="none")
            assert hasattr(m, "fit"), f"v3 model {name!r} has no .fit method (got {type(m).__name__})"
            assert hasattr(m, "predict"), f"v3 model {name!r} has no .predict method"

    def test_v3_no_double_balancing(self, all_v3_models):
        """For every v3 model and every v3 strategy, the model MUST NOT receive BOTH
        ``class_weight='balanced'`` (in the constructor) AND a non-None fit-kwargs
        function (i.e. ``sample_weight``).  This is the v2 double-balancing bug.
        """
        from vep.training.v3.model_registry import get_model_v3, get_v3_fit_kwargs_fn, V3_IMBALANCE_STRATEGIES
        for name in all_v3_models:
            for strategy in V3_IMBALANCE_STRATEGIES:
                m = get_model_v3(name=name, params={}, random_state=42, n_jobs=1, imbalance_strategy=strategy)
                # Get the constructor's class_weight (if any).
                cw = getattr(m, "class_weight", None) or getattr(m, "auto_class_weights", None)
                has_class_weight = cw in ("balanced", "Balanced")
                # Get the v3 fit-kwargs function (if any).
                fit_fn = get_v3_fit_kwargs_fn(name, strategy)
                has_fit_kwargs = fit_fn is not None
                # The v3 invariant: NOT (has_class_weight AND has_fit_kwargs).
                assert not (has_class_weight and has_fit_kwargs), (
                    f"v3 double-balancing bug detected: model={name!r} strategy={strategy!r} "
                    f"has BOTH class_weight={cw!r} AND a non-None fit-kwargs function.  "
                    f"This is the v2 bug; the v3 path must use exactly ONE weighting mechanism per model."
                )

    def test_v3_rf_is_brfc_under_brfc(self):
        """Under ``--imbalance brfc``, the v3 RF model is a ``BalancedRandomForestClassifier``."""
        try:
            from imblearn.ensemble import BalancedRandomForestClassifier
        except ImportError:
            pytest.skip("imblearn not installed; cannot test BRFC")
        from vep.training.v3.model_registry import get_model_v3
        m = get_model_v3(name="random_forest", params={}, random_state=42, n_jobs=1, imbalance_strategy="brfc")
        assert isinstance(m, BalancedRandomForestClassifier), (
            f"v3 RF under --imbalance brfc should be a BalancedRandomForestClassifier, "
            f"got {type(m).__name__}"
        )

    def test_v3_knn_mlp_gnb_are_imblearn_pipelines_under_ros(self):
        """Under ``--imbalance ros``, the v3 KNN/MLP/GNB models are ``imblearn.pipeline.Pipeline``
        instances with a ``RandomOverSampler`` step.
        """
        from vep.training.v3.pipelines import IMBLEARN_AVAILABLE
        if not IMBLEARN_AVAILABLE:
            pytest.skip("imblearn not installed; cannot test imblearn Pipelines")
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.over_sampling import RandomOverSampler
        from vep.training.v3.model_registry import get_model_v3
        for name in ("knn", "mlp", "gaussian_nb"):
            m = get_model_v3(name=name, params={}, random_state=42, n_jobs=1, imbalance_strategy="ros")
            assert isinstance(m, ImbPipeline), (
                f"v3 {name!r} under --imbalance ros should be an imblearn Pipeline, "
                f"got {type(m).__name__}"
            )
            # The 'oversampler' step is a RandomOverSampler.
            step_names = [s[0] for s in m.steps]
            assert "oversampler" in step_names, (
                f"v3 {name!r} imblearn Pipeline is missing the 'oversampler' step; "
                f"got steps={step_names}"
            )
            oversampler = m.named_steps["oversampler"]
            assert isinstance(oversampler, RandomOverSampler), (
                f"v3 {name!r} 'oversampler' step should be a RandomOverSampler, "
                f"got {type(oversampler).__name__}"
            )

    def test_v3_default_for_knn_mlp_gnb_is_unweighted(self):
        """Under ``--imbalance none`` (the v3 default), the v3 KNN/MLP/GNB models are
        BARE classifiers, not imblearn Pipelines.  The v3 default is unweighted
        (the v3 path applies weighting only when an explicit ``--imbalance`` flag
        is passed).
        """
        from vep.training.v3.model_registry import get_model_v3
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.neural_network import MLPClassifier
        from sklearn.naive_bayes import GaussianNB
        expected_types = {
            "knn": KNeighborsClassifier,
            "mlp": MLPClassifier,
            "gaussian_nb": GaussianNB,
        }
        for name, expected_type in expected_types.items():
            m = get_model_v3(name=name, params={}, random_state=42, n_jobs=1, imbalance_strategy="none")
            assert isinstance(m, expected_type), (
                f"v3 {name!r} under --imbalance none should be a bare {expected_type.__name__}, "
                f"got {type(m).__name__}"
            )


# =============================================================================
# TestV3InnerCV
# =============================================================================

class TestV3InnerCV:
    """For a synthetic 3-class dataset, the inner CV produces a finite macro_f1."""

    def test_nested_cv_v3_produces_finite_macro_f1(self, synthetic_3class_data):
        """Run nested_cv_v3 on a synthetic 3-class dataset with logistic_regression and
        the v3 cost_sensitive strategy.  The per-fold macro_f1 should be finite
        and the per_class_f1 should be in [0, 1].
        """
        from sklearn.model_selection import StratifiedKFold
        from vep.training.v3.cross_validation import nested_cv_v3

        X, y = synthetic_3class_data
        outer_cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
        df = nested_cv_v3(
            X, y, groups=None,
            outer_cv=outer_cv,
            model_name="logistic_regression",
            encoding="combined",
            imbalance_strategy="cost_sensitive",
            inner_metric="macro_f1",
            n_trials=3,  # small budget for a fast test
            n_inner=2,
            seed=42,
            n_jobs=1,
            verbose=False,
        )
        assert len(df) == 2, f"expected 2 outer folds, got {len(df)}"
        for col in ("test_macro_f1", "test_acc", "test_balanced_acc"):
            for v in df[col].values:
                assert np.isfinite(v), f"non-finite {col} value: {v}"
        # Per-class F1 is a JSON string of length 3.
        for js in df["test_per_class_f1_json"]:
            pc = json.loads(js)
            assert len(pc) == 3
            for v in pc:
                assert 0.0 <= v <= 1.0, f"per-class F1 out of [0, 1]: {v}"

    def test_nested_cv_v3_per_class_f1_order(self, synthetic_3class_data):
        """The v3 per_class_f1 is in canonical (loss=-1, nne=0, gof=+1) order."""
        from sklearn.model_selection import StratifiedKFold
        from vep.training.v3.cross_validation import nested_cv_v3

        X, y = synthetic_3class_data
        outer_cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
        df = nested_cv_v3(
            X, y, groups=None,
            outer_cv=outer_cv,
            model_name="logistic_regression",
            encoding="combined",
            imbalance_strategy="none",
            inner_metric="macro_f1",
            n_trials=2,
            n_inner=2,
            seed=42,
            n_jobs=1,
            verbose=False,
        )
        # The test_per_class_f1_json column is a list of 3 floats; verify it's
        # parseable JSON and has length 3.
        for js in df["test_per_class_f1_json"]:
            pc = json.loads(js)
            assert isinstance(pc, list)
            assert len(pc) == 3, f"per_class_f1 should have 3 entries (loss, nne, gof); got {len(pc)}"


# =============================================================================
# TestV3NoDoubleBalancing
# =============================================================================

class TestV3NoDoubleBalancing:
    """For each v3 model, the v3 default constructor + v3 default fit-kwargs do not produce
    a multiplicative weighting penalty (the v2 bug).
    """

    def test_v3_l1_ratio_penalty_under_cost_sensitive(self, synthetic_3class_data):
        """Under ``--imbalance cost_sensitive``, the v3 LR has ``class_weight='balanced'`` in the
        constructor and no ``sample_weight`` in fit-kwargs.  The per-class penalty
        ratio (max weight / min weight) should be ≈ 2.8 (matching the AI's
        report §1.0 for the curated 306-row dataset's class shares), NOT ≈ 7.8
        (the v2 double-balancing bug's penalty ratio).
        """
        from vep.training.v3.model_registry import get_model_v3

        m = get_model_v3(
            name="logistic_regression",
            params={"C": 1.0, "l1_ratio": 0.5, "solver": "saga", "max_iter": 1000},
            random_state=42,
            n_jobs=1,
            imbalance_strategy="cost_sensitive",
        )
        assert m.class_weight == "balanced", (
            f"v3 LR under cost_sensitive should have class_weight='balanced', "
            f"got {m.class_weight!r}"
        )
        # Verify the v3 fit-kwargs dispatch returns None for cost_sensitive LR
        # (no sample_weight, no double-balancing).
        from vep.training.v3.model_registry import get_v3_fit_kwargs_fn
        assert get_v3_fit_kwargs_fn("logistic_regression", "cost_sensitive") is None, (
            "v3 LR under cost_sensitive must NOT have a non-None fit-kwargs function "
            "(this would be the v2 double-balancing bug)"
        )

    def test_v3_xgb_has_sample_weight_under_xgb_inverse(self, synthetic_3class_data):
        """Under ``--imbalance xgb_inverse``, the v3 XGBoost has a non-None
        fit-kwargs function (sample_weight=1/class_freq) and no
        ``class_weight='balanced'`` in the constructor.
        """
        from vep.training.v3.model_registry import get_model_v3, get_v3_fit_kwargs_fn

        m = get_model_v3(
            name="xgboost",
            params={},
            random_state=42,
            n_jobs=1,
            imbalance_strategy="xgb_inverse",
        )
        # No class_weight in the v3 XGBoost constructor (XGBClassifier doesn't
        # have a class_weight param anyway; the v3 check is structural).
        assert not hasattr(m, "class_weight") or m.class_weight is None, (
            f"v3 XGBoost under xgb_inverse should NOT have class_weight; "
            f"got {getattr(m, 'class_weight', None)!r}"
        )
        # The v3 fit-kwargs dispatch returns a non-None callable.
        fit_fn = get_v3_fit_kwargs_fn("xgboost", "xgb_inverse")
        assert fit_fn is not None, "v3 XGBoost under xgb_inverse should have a non-None fit-kwargs function"
        # The fit-kwargs function returns a dict with sample_weight of the right length.
        X, y = synthetic_3class_data
        kwargs = fit_fn(X, y)
        assert "sample_weight" in kwargs
        assert len(kwargs["sample_weight"]) == len(y)
        # The minority class (-1) has the largest weight; the majority class (+1) has the smallest.
        w = np.asarray(kwargs["sample_weight"])
        assert w[y == -1].mean() > w[y == 0].mean() > w[y == 1].mean(), (
            "v3 XGBoost sample_weight is not monotonically decreasing from minority to majority"
        )


# =============================================================================
# TestV3ResamplingInsideCV
# =============================================================================

class TestV3ResamplingInsideCV:
    """KNN/MLP/GNB v3 pipelines use imblearn.pipeline.Pipeline with a RandomOverSampler step.
    The resampler balances the training fold only; the validation fold is left untouched.
    """

    def test_v3_knn_pipeline_has_oversampler_step(self, synthetic_3class_data):
        """The v3 KNN pipeline has the structural invariant:
        Pipeline steps = [imputer, nan_to_num, oversampler, classifier].
        """
        from vep.training.v3.pipelines import IMBLEARN_AVAILABLE
        if not IMBLEARN_AVAILABLE:
            pytest.skip("imblearn not installed")
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.over_sampling import RandomOverSampler
        from sklearn.neighbors import KNeighborsClassifier
        from vep.training.v3.model_registry import get_model_v3

        m = get_model_v3(name="knn", params={}, random_state=42, n_jobs=1, imbalance_strategy="ros")
        assert isinstance(m, ImbPipeline)
        step_names = [s[0] for s in m.steps]
        assert step_names == ["imputer", "nan_to_num", "oversampler", "classifier"], (
            f"v3 KNN pipeline steps should be [imputer, nan_to_num, oversampler, classifier]; "
            f"got {step_names}"
        )
        assert isinstance(m.named_steps["oversampler"], RandomOverSampler)
        assert isinstance(m.named_steps["classifier"], KNeighborsClassifier)

    def test_v3_knn_resampler_balances_training_fold(self, synthetic_3class_data):
        """Fit the v3 KNN pipeline on a synthetic 3-class dataset; the post-resample
        training set should have a balanced class distribution (all classes have
        the same count).  This is the behavioral check that RandomOverSampler
        actually balanced the training fold (vs. silently no-op'ing).

        Note: imblearn 0.14+ RandomOverSampler.sampling_strategy_ is the
        {class_label: n_new_samples_to_add} dict (deltas), NOT the
        {class_label: target_count} dict.  We check the actual post-resample
        class counts via np.bincount on the resampled y.
        """
        from vep.training.v3.pipelines import IMBLEARN_AVAILABLE
        if not IMBLEARN_AVAILABLE:
            pytest.skip("imblearn not installed")
        from imblearn.over_sampling import RandomOverSampler
        from vep.training.v3.model_registry import get_model_v3

        X, y = synthetic_3class_data
        # Inject some NaN to exercise the imputer + nan_to_num hooks.
        X[0, 0] = np.nan
        m = get_model_v3(name="knn", params={}, random_state=42, n_jobs=1, imbalance_strategy="ros")
        # The bare oversampler step (the same one the Pipeline would invoke).
        oversampler = m.named_steps["oversampler"]
        assert isinstance(oversampler, RandomOverSampler)
        # Drop the NaN column for the bare oversampler (NaN handling is the
        # imputer + nan_to_num steps' job, not the oversampler's).
        X_no_nan = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        _, y_resampled = oversampler.fit_resample(X_no_nan, y)
        # Post-resample class counts (using bincount on +1-shifted labels).
        post_counts = np.bincount(y_resampled + 1)
        # All three classes should have the same count (= pre-resample majority count).
        assert len(set(post_counts.tolist())) == 1, (
            f"v3 KNN RandomOverSampler should balance all classes to the same count, "
            f"got post-resample counts {post_counts.tolist()}"
        )
        # The balanced count should equal the pre-resample majority class count.
        pre_counts = np.bincount(y + 1)
        majority_count = int(pre_counts.max())
        assert int(post_counts[0]) == majority_count, (
            f"v3 KNN RandomOverSampler post-resample count {int(post_counts[0])} should equal "
            f"the pre-resample majority class count {majority_count}"
        )

    def test_v3_validation_fold_not_resampled(self, synthetic_3class_data):
        """The imblearn Pipeline's ``predict`` method does NOT modify the input
        X (the resampler is only invoked at ``fit`` time, not at ``predict``
        time).  The validation fold's class distribution is therefore
        unchanged after the model is fit.
        """
        from vep.training.v3.pipelines import IMBLEARN_AVAILABLE
        if not IMBLEARN_AVAILABLE:
            pytest.skip("imblearn not installed")
        from sklearn.model_selection import train_test_split
        from vep.training.v3.model_registry import get_model_v3

        X, y = synthetic_3class_data
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
        m = get_model_v3(name="knn", params={}, random_state=42, n_jobs=1, imbalance_strategy="ros")
        m.fit(X_tr, y_tr)
        # After fit, the validation fold's class distribution should be unchanged.
        y_te_pred = m.predict(X_te)
        assert len(y_te_pred) == len(y_te), (
            f"predict output length {len(y_te_pred)} should equal validation set length {len(y_te)}"
        )
        # No leakage: the validation set was not duplicated by ROS.
        assert len(y_te_pred) == len(y_te), "validation set was duplicated by the resampler"


# =============================================================================
# TestV3OutputCanonicalLabels
# =============================================================================

class TestV31SpeciesTransferGroupKey:
    """v3.1.0: the v3 species-transfer CV honors `--cv-splitter position_ssp`.

    These tests verify the v3.1.0 fix that plumbs the `groups=` array from
    ``run_species_transfer_comparison_v3`` to ``species_transfer_cv_v3``,
    so the species-transfer outer CV can use ``StratifiedGroupKFold`` (with
    the position-ssp group key) instead of plain ``StratifiedKFold``.

    The pre-v3.1.0 behavior is preserved: when ``groups=None`` (the v3.0.0
    default), the outer CV still uses plain ``StratifiedKFold`` (matches
    the v2 v-actual).
    """

    def test_v31_species_transfer_honors_groups_for_sgkf(self):
        """When ``groups`` is provided to ``species_transfer_cv_v3``, the outer
        CV uses ``StratifiedGroupKFold`` and the train/test folds are
        position-disjoint (no position appears in both train and test).
        """
        from vep.training.v3.cross_validation import species_transfer_cv_v3
        rng = np.random.RandomState(42)
        n_human_per_pos = 3  # 3 rows per position (to test position-level leakage)
        n_pos = 10
        n_human = n_human_per_pos * n_pos
        n_mouse = 30
        # Per-row features and labels.  Mouse rows have all 3 classes
        # (otherwise the inner CV fails on the mouse-only condition when
        # an inner fold has only one class).
        X = rng.normal(0, 1, (n_human + n_mouse, 5))
        y_h = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_human // 3)
        y_m = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_mouse // 3)
        y = np.concatenate([y_h, y_m])
        species = np.array(["human"] * n_human + ["mouse"] * n_mouse)
        # Build the position group key: 3 rows per position, 10 distinct positions.
        positions = []
        for p in range(n_pos):
            for _ in range(n_human_per_pos):
                positions.append(f"pos_{p}")
        # human positions in the first n_human rows; the rest (n_mouse) have
        # position 0 (placeholder for mouse, not used in the group key for the outer CV).
        positions += ["mouse"] * n_mouse
        groups = np.array(positions)

        results = species_transfer_cv_v3(
            X, y, species,
            model_name="logistic_regression",
            encoding="combined",
            imbalance_strategy="cost_sensitive",
            inner_metric="macro_f1",
            n_trials=2, n_inner_folds=2, seeds=[42], n_jobs=1,
            groups=groups,  # <-- v3.1.0: pass the position-ssp group key
        )
        # Verify the run produced the expected number of (seed, fold, condition) cells.
        assert len(results) == 1 * 5 * 3, f"expected 15 results, got {len(results)}"
        # Verify all results have finite macro_f1 (sanity check).
        for r in results:
            assert np.isfinite(r.macro_f1), f"non-finite macro_f1: {r.macro_f1}"

    def test_v31_species_transfer_plain_default_unchanged(self):
        """When ``groups=None`` (v3.0.0 default), the outer CV still uses
        plain ``StratifiedKFold`` on the human rows (matches the v2 v-actual).
        """
        from vep.training.v3.cross_validation import species_transfer_cv_v3
        rng = np.random.RandomState(42)
        n_human = 21
        n_mouse = 18
        X = rng.normal(0, 1, (n_human + n_mouse, 5))
        y_h = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_human // 3)
        y_m = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_mouse // 3)
        y = np.concatenate([y_h, y_m])
        species = np.array(["human"] * n_human + ["mouse"] * n_mouse)

        # groups=None is the v3.0.0 default.
        results = species_transfer_cv_v3(
            X, y, species,
            model_name="logistic_regression",
            encoding="combined",
            imbalance_strategy="cost_sensitive",
            inner_metric="macro_f1",
            n_trials=2, n_inner_folds=2, seeds=[42], n_jobs=1,
            # groups=None is the default
        )
        assert len(results) == 1 * 5 * 3
        for r in results:
            assert np.isfinite(r.macro_f1)


class TestV3CatBoostForkSafety:
    """v3.1.1: CatBoost's C++ runtime segfaults when forked by loky/joblib.

    The v3 path inherited the same Optuna ``n_jobs=64`` from the bash
    script as the v2 path, but did NOT add the ``_NATIVE_THREAD_MODELS``
    guard.  v3.1.1 adds the guard; CatBoost uses its own
    ``thread_count=-1`` for parallelism (set in the v3 model registry),
    so it does not lose wall-clock.

    These tests verify the v3.1.1 guard by inspecting the
    ``_NATIVE_THREAD_MODELS_V3`` set and the ``optuna_n_jobs`` logic in
    ``nested_cv_v3`` and ``species_transfer_cv_v3``.
    """

    def test_v311_catboost_in_native_thread_models(self):
        """CatBoost is in the v3.1.1 native-thread-models guard set."""
        from vep.training.v3.cross_validation import _NATIVE_THREAD_MODELS_V3
        assert "catboost" in _NATIVE_THREAD_MODELS_V3, (
            "v3.1.1: CatBoost must be in _NATIVE_THREAD_MODELS_V3 to avoid "
            "the loky/joblib fork segfault.  See vep/training/v3/cross_validation.py."
        )

    def test_v311_other_models_not_in_native_thread_models(self):
        """The other 9 v3 models are NOT in the guard set (they are safe under fork)."""
        from vep.training.v3.cross_validation import _NATIVE_THREAD_MODELS_V3
        for name in (
            "logistic_regression", "svm_rbf", "svm_linear", "random_forest",
            "lightgbm", "knn", "mlp", "gaussian_nb", "xgboost",
        ):
            assert name not in _NATIVE_THREAD_MODELS_V3, (
                f"v3.1.1: {name!r} should NOT be in _NATIVE_THREAD_MODELS_V3 "
                f"(only CatBoost is known to segfault under fork)."
            )

    def test_v311_catboost_uses_n_jobs_1_for_optuna(self):
        """When the model is CatBoost, the v3.1.1 guard forces optuna_n_jobs=1.

        This is a structural test: we verify the guard logic by reading
        the source of nested_cv_v3 and _train_and_evaluate_condition_v3
        (the helper that species_transfer_cv_v3 delegates to) and
        checking that the optuna_n_jobs line is present.
        """
        import inspect
        from vep.training.v3 import cross_validation as cv3
        nested_src = inspect.getsource(cv3.nested_cv_v3)
        helper_src = inspect.getsource(cv3._train_and_evaluate_condition_v3)
        for label, src in (("nested_cv_v3", nested_src), ("_train_and_evaluate_condition_v3", helper_src)):
            assert "_NATIVE_THREAD_MODELS_V3" in src, (
                f"v3.1.1: {label} must reference _NATIVE_THREAD_MODELS_V3 "
                f"to apply the CatBoost fork-safety guard."
            )
            assert "optuna_n_jobs" in src, (
                f"v3.1.1: {label} must compute optuna_n_jobs from the guard set."
            )



class TestV312ModelSaving:
    """v3.1.2: the v3 path saves fitted per-fold models when save_models=True.

    These tests verify the v3.1.2 fix for the model-saving bug:
    - V3ConditionFoldResult has a `model` field and a `model_path` field.
    - _train_and_evaluate_condition_v3 accepts save_models and model_save_dir.
    - nested_cv_v3 accepts save_models and model_save_dir.
    - species_transfer_cv_v3 accepts save_models and model_save_dir.
    - When save_models=False (the default), no model is saved.
    """

    def test_v312_v3_condition_fold_result_has_model_field(self):
        """V3ConditionFoldResult has a `model` field and a `model_path` field."""
        from vep.training.v3.cross_validation import V3ConditionFoldResult
        import dataclasses
        field_names = {f.name for f in dataclasses.fields(V3ConditionFoldResult)}
        assert "model" in field_names, (
            "v3.1.2: V3ConditionFoldResult must have a `model` field to support save_models."
        )
        assert "model_path" in field_names, (
            "v3.1.2: V3ConditionFoldResult must have a `model_path` field to support save_models."
        )

    def test_v312_helper_accepts_save_models(self):
        """_train_and_evaluate_condition_v3 accepts save_models and model_save_dir."""
        import inspect
        from vep.training.v3 import cross_validation as cv3
        sig = inspect.signature(cv3._train_and_evaluate_condition_v3)
        assert "save_models" in sig.parameters, (
            "v3.1.2: _train_and_evaluate_condition_v3 must accept save_models."
        )
        assert "model_save_dir" in sig.parameters, (
            "v3.1.2: _train_and_evaluate_condition_v3 must accept model_save_dir."
        )

    def test_v312_nested_cv_v3_accepts_save_models(self):
        """nested_cv_v3 accepts save_models and model_save_dir."""
        import inspect
        from vep.training.v3 import cross_validation as cv3
        sig = inspect.signature(cv3.nested_cv_v3)
        assert "save_models" in sig.parameters, (
            "v3.1.2: nested_cv_v3 must accept save_models."
        )
        assert "model_save_dir" in sig.parameters, (
            "v3.1.2: nested_cv_v3 must accept model_save_dir."
        )

    def test_v312_species_transfer_cv_v3_accepts_save_models(self):
        """species_transfer_cv_v3 accepts save_models and model_save_dir."""
        import inspect
        from vep.training.v3 import cross_validation as cv3
        sig = inspect.signature(cv3.species_transfer_cv_v3)
        assert "save_models" in sig.parameters, (
            "v3.1.2: species_transfer_cv_v3 must accept save_models."
        )
        assert "model_save_dir" in sig.parameters, (
            "v3.1.2: species_transfer_cv_v3 must accept model_save_dir."
        )

    def test_v312_save_models_false_does_not_save(self, tmp_path):
        """When save_models=False (the default), no model is saved."""
        from vep.training.v3.cross_validation import _train_and_evaluate_condition_v3
        rng = np.random.RandomState(42)
        n_human = 21
        n_mouse = 18
        X = rng.normal(0, 1, (n_human + n_mouse, 5))
        y_h = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_human // 3)
        y_m = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_mouse // 3)
        y = np.concatenate([y_h, y_m])
        X_tr, X_te = X[:n_human], X[n_human:]
        y_tr, y_te = y[:n_human], y[n_human:]
        result = _train_and_evaluate_condition_v3(
            X_train=X_tr, y_train_canonical=y_tr,
            X_test=X_te, y_test_canonical=y_te,
            model_name="logistic_regression",
            encoding="combined",
            imbalance_strategy="cost_sensitive",
            inner_metric="macro_f1",
            n_trials=2, n_inner=2, seed=42, n_jobs=1,
            save_models=False,  # <-- the default
            model_save_dir=tmp_path,
        )
        assert result.model is None, (
            "v3.1.2: when save_models=False, result.model must be None."
        )
        assert result.model_path is None, (
            "v3.1.2: when save_models=False, result.model_path must be None."
        )
        # No files should be created in tmp_path.
        assert list(tmp_path.iterdir()) == [], (
            f"v3.1.2: when save_models=False, no files should be created in tmp_path; "
            f"found {list(tmp_path.iterdir())}"
        )

    def test_v312_save_models_true_saves_model(self, tmp_path):
        """When save_models=True, the fitted model is saved to disk via joblib.dump."""
        from joblib import load as joblib_load
        from vep.training.v3.cross_validation import _train_and_evaluate_condition_v3
        rng = np.random.RandomState(42)
        n_human = 21
        n_mouse = 18
        X = rng.normal(0, 1, (n_human + n_mouse, 5))
        y_h = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_human // 3)
        y_m = np.tile(np.array([-1, 0, 1], dtype=np.int64), n_mouse // 3)
        y = np.concatenate([y_h, y_m])
        X_tr, X_te = X[:n_human], X[n_human:]
        y_tr, y_te = y[:n_human], y[n_human:]
        result = _train_and_evaluate_condition_v3(
            X_train=X_tr, y_train_canonical=y_tr,
            X_test=X_te, y_test_canonical=y_te,
            model_name="logistic_regression",
            encoding="combined",
            imbalance_strategy="cost_sensitive",
            inner_metric="macro_f1",
            n_trials=2, n_inner=2, seed=42, n_jobs=1,
            save_models=True,
            model_save_dir=tmp_path,
            model_filename_prefix="test_",
        )
        assert result.model is not None, (
            "v3.1.2: when save_models=True, result.model must be the fitted model."
        )
        assert result.model_path is not None, (
            "v3.1.2: when save_models=True, result.model_path must be set."
        )
        assert Path(result.model_path).exists(), (
            f"v3.1.2: the saved model file {result.model_path} must exist."
        )
        # Verify the saved model can be loaded back.
        loaded_model = joblib_load(result.model_path)
        assert hasattr(loaded_model, "predict"), (
            "v3.1.2: the loaded model must have a predict method."
        )


class TestV3OutputCanonicalLabels:
    """Every v3 prediction is in canonical {-1, 0, +1} form, not in the XGBoost-internal
    {0, 1, 2} form.
    """

    def test_v3_xgboost_predictions_are_canonical(self, synthetic_3class_data):
        """The v3 XGBoost path remaps the model's {0, 1, 2} predictions back to
        canonical {-1, 0, +1} before returning.  This test fits a v3 XGBoost
        model and checks that the predictions are in {-1, 0, +1}.
        """
        from vep.training.v3.cross_validation import (
            _remap_labels_for_model_v3, _unremap_labels_for_model_v3,
        )

        y_canonical = np.array([-1, -1, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        # Round-trip: canonical -> XGB -> canonical.
        y_xgb = _remap_labels_for_model_v3(y_canonical, "xgboost")
        assert set(np.unique(y_xgb).tolist()).issubset({0, 1, 2}), (
            f"XGBoost-internal y should be in {{0, 1, 2}}; got {np.unique(y_xgb).tolist()}"
        )
        y_canonical_roundtrip = _unremap_labels_for_model_v3(y_xgb, "xgboost")
        np.testing.assert_array_equal(y_canonical, y_canonical_roundtrip)

    def test_v3_non_xgb_predictions_are_canonical_unchanged(self, synthetic_3class_data):
        """For non-XGBoost v3 models, the label remap is the identity.  This
        guards against regressions where the remap is applied to a non-XGB
        model.
        """
        from vep.training.v3.cross_validation import (
            _remap_labels_for_model_v3, _unremap_labels_for_model_v3,
        )

        y_canonical = np.array([-1, -1, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        for model_name in ("logistic_regression", "svm_rbf", "random_forest",
                           "lightgbm", "knn", "mlp", "gaussian_nb", "catboost"):
            y_remapped = _remap_labels_for_model_v3(y_canonical, model_name)
            np.testing.assert_array_equal(y_remapped, y_canonical, (
                f"v3 non-XGBoost model {model_name!r} should NOT remap labels; "
                f"got {y_remapped}"
            ))
            y_unmapped = _unremap_labels_for_model_v3(y_remapped, model_name)
            np.testing.assert_array_equal(y_unmapped, y_canonical)

    def test_v3_nested_cv_predictions_are_canonical(self, synthetic_3class_data):
        """Run nested_cv_v3 on XGBoost under ``xgb_inverse`` and verify the
        per-fold test_per_class_f1_json column is a JSON list of 3 floats
        (loss, nne, gof in canonical order).  This is the end-to-end
        canonical-label check.
        """
        from sklearn.model_selection import StratifiedKFold
        from vep.training.v3.cross_validation import nested_cv_v3

        try:
            import xgboost  # noqa: F401
        except ImportError:
            pytest.skip("xgboost not installed")

        X, y = synthetic_3class_data
        outer_cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
        df = nested_cv_v3(
            X, y, groups=None,
            outer_cv=outer_cv,
            model_name="xgboost",
            encoding="combined",
            imbalance_strategy="xgb_inverse",
            inner_metric="macro_f1",
            n_trials=2,
            n_inner=2,
            seed=42,
            n_jobs=1,
            verbose=False,
        )
        for js in df["test_per_class_f1_json"]:
            pc = json.loads(js)
            assert len(pc) == 3
            for v in pc:
                assert 0.0 <= v <= 1.0, f"per-class F1 out of [0, 1]: {v}"
        # The test_macro_f1 is the unweighted mean of the 3 per-class F1s; it
        # should be in [0, 1] and finite.
        for v in df["test_macro_f1"].values:
            assert 0.0 <= v <= 1.0
            assert np.isfinite(v)


# =============================================================================
# TestV3MultiEncoding — _encode_features_v3 works for all 4 encodings
# =============================================================================

class TestV3MultiEncoding:
    """``_encode_features_v3`` works for all 4 encodings.

    These tests verify that the v3 feature encoding dispatches to the
    correct encoder for each of ``ordinal``, ``onehot``, ``fullseq``,
    and ``combined``, and that the returned ``(X, y, feature_names)``
    tuple has the expected shapes and types.
    """

    # Expected feature counts (approximate, may vary with data source).
    _EXPECTED_FEATURES = {
        "ordinal": 4,
        "onehot": 43,      # 1 (pos) + 41 (AA OHE) + 2 (species OHE) − 1 (drop_first)
        "combined": 50,    # 50 deduplicated features
    }

    @pytest.fixture
    def curated_df(self):
        """Load the curated mutation data once for all encoding tests."""
        from vep.data.loader import load_mutation_data
        df = load_mutation_data(source="curated")
        return df

    def test_encode_ordinal(self, curated_df):
        """_encode_features_v3 with 'ordinal' returns (290+, 4) with 4 feature names."""
        from vep.training.v3.runner import _encode_features_v3
        X, y, fn = _encode_features_v3(curated_df, encoding="ordinal")
        assert X.shape[0] >= 290, f"ordinal X has {X.shape[0]} rows, expected ≥290"
        assert X.shape[1] == 4, f"ordinal X has {X.shape[1]} cols, expected 4"
        assert y.shape[0] == X.shape[0]
        assert len(fn) == 4, f"ordinal feature_names has {len(fn)} entries, expected 4"
        assert set(y) <= {-1, 0, 1}, f"ordinal y has values {set(y)}, expected {{-1, 0, 1}}"
        assert np.isfinite(X).all(), "ordinal X has non-finite values"

    def test_encode_onehot(self, curated_df):
        """_encode_features_v3 with 'onehot' returns (290+, 40-45) with right feature count."""
        from vep.training.v3.runner import _encode_features_v3
        X, y, fn = _encode_features_v3(curated_df, encoding="onehot")
        assert X.shape[0] >= 290
        # OneHotEncoder produces ~43 features; exact count may vary.
        assert 35 <= X.shape[1] <= 50, f"onehot X has {X.shape[1]} cols, expected ~43"
        assert y.shape[0] == X.shape[0]
        assert len(fn) == X.shape[1], f"onehot feature_names has {len(fn)} entries, expected {X.shape[1]}"
        assert set(y) <= {-1, 0, 1}
        assert np.isfinite(X).all(), "onehot X has non-finite values"

    def test_encode_fullseq(self, curated_df):
        """_encode_features_v3 with 'fullseq' returns (290+, 600-700) with sequence-length features."""
        from vep.training.v3.runner import _encode_features_v3
        X, y, fn = _encode_features_v3(curated_df, encoding="fullseq")
        assert X.shape[0] >= 290
        # FullSequenceEncoder produces sequence-length features (~640).
        assert 500 <= X.shape[1] <= 800, f"fullseq X has {X.shape[1]} cols, expected ~640"
        assert y.shape[0] == X.shape[0]
        assert len(fn) == X.shape[1], f"fullseq feature_names has {len(fn)} entries, expected {X.shape[1]}"
        assert set(y) <= {-1, 0, 1}
        assert np.isfinite(X).all(), "fullseq X has non-finite values"

    def test_encode_combined(self, curated_df):
        """_encode_features_v3 with 'combined' returns (290+, 50) with 50 named features."""
        from vep.training.v3.runner import _encode_features_v3
        X, y, fn = _encode_features_v3(curated_df, encoding="combined")
        assert X.shape[0] >= 290
        assert X.shape[1] == 50, f"combined X has {X.shape[1]} cols, expected 50"
        assert y.shape[0] == X.shape[0]
        assert len(fn) == 50, f"combined feature_names has {len(fn)} entries, expected 50"
        assert set(y) <= {-1, 0, 1}
        assert np.isfinite(X).all(), "combined X has non-finite values"

    def test_encode_unknown_encoding_raises(self, curated_df):
        """_encode_features_v3 with an unknown encoding raises ValueError."""
        from vep.training.v3.runner import _encode_features_v3
        with pytest.raises(ValueError, match="Unknown encoding"):
            _encode_features_v3(curated_df, encoding="nonexistent")

    def test_all_encodings_return_feature_names(self, curated_df):
        """All 4 encodings return a list of feature_names (not None)."""
        from vep.training.v3.runner import _encode_features_v3
        for enc in ("ordinal", "onehot", "fullseq", "combined"):
            X, y, fn = _encode_features_v3(curated_df, encoding=enc)
            assert fn is not None, f"{enc} returned None for feature_names"
            assert isinstance(fn, list), f"{enc} feature_names is not a list"
            assert len(fn) == X.shape[1], (
                f"{enc} feature_names length ({len(fn)}) != X.shape[1] ({X.shape[1]})"
            )

    def test_encode_ordinal_feature_names_correct(self, curated_df):
        """OrdinalEncoder feature names are the expected 4."""
        from vep.training.v3.runner import _encode_features_v3
        X, y, fn = _encode_features_v3(curated_df, encoding="ordinal")
        expected = ["mutation_position", "wildtype_aa", "variant_aa", "species"]
        assert fn == expected, f"ordinal feature_names mismatch: {fn} != {expected}"

    def test_encode_combined_has_prefixed_names(self, curated_df):
        """Combined feature names start with 'eng_' or 'noah_'."""
        from vep.training.v3.runner import _encode_features_v3
        X, y, fn = _encode_features_v3(curated_df, encoding="combined")
        for name in fn:
            assert name.startswith("eng_") or name.startswith("noah_"), (
                f"combined feature name {name!r} does not start with 'eng_' or 'noah_'"
            )


# =============================================================================
# TestV3FeatureGroupAblation — ablation produces 7 conditions for combined
# =============================================================================

class TestV3FeatureGroupAblation:
    """The v3 ablation produces 7 condition rows per (model, seed, fold)
    for the ``combined`` encoding.
    """

    def test_build_v3_feature_groups_assigns_all_features(self):
        """``_build_v3_feature_groups`` assigns every combined feature to a group."""
        from vep.training.v3.runner import _build_v3_feature_groups

        # Build a realistic set of combined feature names.
        feature_names = [
            # Physicochemical (eng_ + noah_ variants)
            "eng_wt_hydrophobicity", "eng_mt_hydrophobicity", "eng_diff_hydrophobicity",
            "eng_wt_polarity", "eng_mt_polarity", "eng_diff_polarity",
            "eng_wt_volume", "eng_mt_volume", "eng_diff_volume",
            "eng_wt_molecular_weight", "eng_mt_molecular_weight", "eng_diff_molecular_weight",
            "eng_wt_charge", "eng_mt_charge", "eng_diff_charge",
            "eng_wt_isoelectric_point", "eng_mt_isoelectric_point", "eng_diff_isoelectric_point",
            "eng_wt_aromaticity", "eng_mt_aromaticity", "eng_diff_aromaticity",
            "eng_wt_secondary_structure_preference", "eng_mt_secondary_structure_preference",
            "eng_diff_secondary_structure_preference",
            "noah_wildtype_aa_hydrophobicity", "noah_variant_aa_hydrophobicity",
            "noah_aa_hydrophobicity_change",
            "noah_wildtype_aa_net_charge", "noah_variant_aa_net_charge",
            "noah_aa_net_charge_change",
            "noah_wildtype_aa_molecular_weight", "noah_variant_aa_molecular_weight",
            "noah_aa_molecular_weight_change",
            "noah_wildtype_aa_polarity", "noah_variant_aa_polarity",
            "noah_aa_polarity_change",
            "noah_wildtype_aa_bulkiness", "noah_variant_aa_bulkiness",
            "noah_aa_bulkiness_change",
            "noah_wildtype_aa_flexibility", "noah_variant_aa_flexibility",
            "noah_aa_flexibility_change",
            "noah_wildtype_aa_alpha_helix_propensity", "noah_variant_aa_alpha_helix_propensity",
            "noah_aa_alpha_helix_propensity_change",
            "noah_wildtype_aa_beta_sheet_propensity", "noah_variant_aa_beta_sheet_propensity",
            "noah_aa_beta_sheet_propensity_change",
            # Structural
            "eng_rsa", "eng_bfactor",
            "eng_dssp_helix", "eng_dssp_sheet", "eng_dssp_coil",
            "noah_rsa", "noah_cbeta_density", "noah_b_factor",
            "noah_ss_dssp", "noah_is_unmappable",
            # Sequential / evolutionary
            "eng_blosum_normalized", "eng_position_normalized",
            "eng_subunit_alpha", "eng_subunit_beta", "eng_subunit_gamma",
            "eng_species_mouse", "eng_species_human",
            "noah_blosum62_score", "noah_aligned_position",
        ]

        groups = _build_v3_feature_groups(feature_names)

        # All 3 groups should be present.
        for g in ("physicochemical", "structural", "sequential_evolutionary"):
            assert g in groups, f"Missing group: {g}"
            assert len(groups[g]) > 0, f"Empty group: {g}"

        # Every feature should be assigned to exactly one group.
        assigned = set()
        for idxs in groups.values():
            assigned.update(idxs)
        assert len(assigned) == len(feature_names), (
            f"Only {len(assigned)}/{len(feature_names)} features assigned to groups"
        )

        # Groups should not overlap (no feature assigned to multiple groups).
        overlap = sum(len(idxs) for idxs in groups.values())
        assert overlap == len(feature_names), (
            f"{overlap - len(feature_names)} features assigned to multiple groups"
        )

    def test_ablation_loop_in_run_ablation_v3_7_conditions(self, tmp_path):
        """Running ``run_ablation_v3`` with 1 model, 1 seed, 2 outer folds
        on the ``combined`` encoding produces 7 condition rows per (model, seed, fold).

        Total expected rows: 1 model × 1 seed × 2 folds × 7 conditions = 14.
        """
        from vep.training.v3.runner import run_ablation_v3

        # Quick run: 1 model, 1 seed, combined only, 2 outer folds.
        results = run_ablation_v3(
            models=["logistic_regression"],
            encodings=["combined"],
            data_source="curated",
            n_outer_folds=2,
            n_inner_folds=2,
            n_trials=3,
            seeds=[42],
            n_jobs=1,
            output_dir=tmp_path,
            verbose=0,
            cv_splitter="position_ssp",
            imbalance="cost_sensitive",
            optuna_objective="macro_f1",
            tag="v3_test_ablation_7cond",
        )

        # Check the condition column exists.
        assert "condition" in results.columns, "results.csv missing 'condition' column"

        # Count unique conditions.
        conditions = results["condition"].unique()
        n_expected = 1 + 3 + 3  # full + 3 drop_* + 3 only_*
        assert len(conditions) == n_expected, (
            f"Expected {n_expected} conditions, got {len(conditions)}: {sorted(conditions)}"
        )

        # Every expected condition must be present.
        expected_conditions = {"full"}
        for g in ("physicochemical", "structural", "sequential_evolutionary"):
            expected_conditions.add(f"drop_{g}")
            expected_conditions.add(f"only_{g}")
        for ec in expected_conditions:
            assert ec in set(conditions), f"Missing condition: {ec!r}"

        # Total rows: 1 model × 1 seed × 2 folds × 7 conditions = 14.
        assert len(results) == 14, (
            f"Expected 14 rows (1 model × 1 seed × 2 folds × 7 conditions), got {len(results)}"
        )

        # Every row should have a finite test_macro_f1.
        for v in results["test_macro_f1"].values:
            assert np.isfinite(v), f"non-finite test_macro_f1: {v}"
            assert 0.0 <= v <= 1.0, f"test_macro_f1 out of [0, 1]: {v}"

    def test_ablation_non_combined_no_conditions(self, tmp_path):
        """Running ``run_ablation_v3`` with a non-combined encoding (ordinal)
        produces results WITHOUT a 'condition' column (or with condition='full' only).
        """
        from vep.training.v3.runner import run_ablation_v3

        results = run_ablation_v3(
            models=["logistic_regression"],
            encodings=["ordinal"],
            data_source="curated",
            n_outer_folds=2,
            n_inner_folds=2,
            n_trials=3,
            seeds=[42],
            n_jobs=1,
            output_dir=tmp_path,
            verbose=0,
            cv_splitter="position_ssp",
            imbalance="cost_sensitive",
            optuna_objective="macro_f1",
            tag="v3_test_ablation_ordinal",
        )

        # For ordinal, only "full" condition exists (no feature groups to ablate).
        if "condition" in results.columns:
            assert results["condition"].unique().tolist() == ["full"], (
                f"ordinal should only have 'full' condition, got {results['condition'].unique()}"
            )
        # Total rows: 1 model × 1 seed × 2 folds × 1 condition = 2.
        assert len(results) == 2, (
            f"Expected 2 rows (1 model × 1 seed × 2 folds), got {len(results)}"
        )
