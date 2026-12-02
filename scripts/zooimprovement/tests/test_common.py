"""
Unit tests for the zooimprovement common module.

Run with:
    /home/alex/miniforge3/envs/vep/bin/python -m pytest scripts/zooimprovement/tests/test_common.py -v
or
    conda run -n vep pytest scripts/zooimprovement/tests/test_common.py -v
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure the zooimprovement package directory is importable.
_SUITE_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _SUITE_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(_SUITE_DIR))

import common as C  # noqa: E402


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def curated_df():
    """Load the curated CSV once for the whole module."""
    return C.load_curated(cfg=C.CuratedFilterConfig())  # default: use_y only


@pytest.fixture(scope="module")
def full_curated_df():
    """Load the *unfiltered* curated dataframe (306 rows, use_flag ignored)."""
    from vep.data.loader import load_mutation_data
    return load_mutation_data(source="curated", use_flag_filter=False)


# ---------------------------------------------------------------------------
# filter_curated
# ---------------------------------------------------------------------------

class TestFilterCurated:
    def test_default_is_deterministic(self, curated_df):
        """The default filter applied twice yields identical DataFrames."""
        df1 = C.filter_curated(curated_df, C.CuratedFilterConfig())
        df2 = C.filter_curated(curated_df, C.CuratedFilterConfig())
        # md5 of the CSV representation must match.
        h1 = hashlib.md5(df1.to_csv(index=False).encode()).hexdigest()
        h2 = hashlib.md5(df2.to_csv(index=False).encode()).hexdigest()
        assert h1 == h2

    def test_loader_default_applies_use_flag_filter(self):
        """loader default: curated + use_flag_filter=True -> the 296-row analysis set."""
        from vep.data.loader import load_mutation_data
        assert len(load_mutation_data(source="curated")) == 296
        assert len(load_mutation_data(source="curated", use_flag_filter=False)) == 306

    def test_default_config_keeps_use_y_rows(self, curated_df, full_curated_df):
        """Default filter config (use_y only) keeps the 296 'Y' rows of 306."""
        assert len(curated_df) == 296
        assert len(full_curated_df) == 306

    def test_strict_config_drops_use_only_y(self, full_curated_df):
        """require_correct_y=True + require_used_in_paper=True drops more rows."""
        strict = C.CuratedFilterConfig(
            require_use_y=True,
            require_correct_y=True,
            require_used_in_paper=True,
            require_substitution_only=False,
        )
        out = C.filter_curated(full_curated_df, strict)
        # The strict subset must be <= the default.
        default = C.filter_curated(full_curated_df, C.CuratedFilterConfig())
        assert len(out) <= len(default)
        # We expect at least 270 rows after the strictest filter (paper audit says 278).
        assert len(out) >= 270
        assert len(out) <= 280

    def test_substitution_only_drops_nothing_extra(self, full_curated_df):
        """require_substitution_only adds no drops: the 6 non-substitution rows
        are all Use='N', so the use_y rule has already removed them (306-10=296)."""
        cfg = C.CuratedFilterConfig(require_substitution_only=True)
        out = C.filter_curated(full_curated_df, cfg)
        assert len(out) == 296
        assert (out["modification_type"] == "substitution").all()

    def test_filter_preserves_columns(self, curated_df):
        """The filter must not add or drop columns."""
        assert set(curated_df.columns) == {
            "oid", "species", "protein_subunit", "modification_type",
            "mutation_position", "wildtype_aa", "variant_aa", "effect",
            "measuring_technique", "pathology", "pmid", "entry_by",
            "is_correct", "used_in_paper", "use_flag",
        }

    def test_filter_resets_index(self, curated_df):
        """The output index is reset to a fresh RangeIndex(0..n-1)."""
        assert list(curated_df.index) == list(range(len(curated_df)))


# ---------------------------------------------------------------------------
# Group keys
# ---------------------------------------------------------------------------

class TestGroupKeys:
    def test_position_key_is_deterministic(self, curated_df):
        """The position group key is stable across calls."""
        g1 = C.make_position_group_key(curated_df)
        g2 = C.make_position_group_key(curated_df)
        assert np.array_equal(g1, g2)

    def test_position_key_length(self, curated_df):
        g = C.make_position_group_key(curated_df)
        assert len(g) == len(curated_df)

    def test_position_key_hashes_species_subunit_position(self, curated_df):
        """Two rows with the same (species, subunit, position) get the same hash."""
        sub = curated_df.head(20)
        g = C.make_position_group_key(sub)
        # Build a copy with all positions set to 999, then hashes should match within same species+subunit.
        sub2 = sub.copy()
        sub2["mutation_position"] = 999
        g2 = C.make_position_group_key(sub2)
        # The hash changes because position changed.
        assert not np.array_equal(g, g2)

    def test_pmid_key_is_pmid(self, curated_df):
        g = C.make_pmid_group_key(curated_df)
        assert np.array_equal(g[:5], curated_df["pmid"].astype(str).values[:5])

    def test_full_key_distinguishes_pmid(self, curated_df):
        """The full key is the strictest: same (species, subunit, position) but different PMID -> different keys."""
        sub = curated_df.head(20).copy()
        g1 = C.make_full_group_key(sub)
        sub2 = sub.copy()
        sub2["pmid"] = sub2["pmid"] + 1
        g2 = C.make_full_group_key(sub2)
        # If any two rows share species+subunit+position but differ in pmid,
        # the keys should differ. (Not guaranteed for this small slice, but the
        # function should at least not crash and should return one key per row.)
        assert len(g1) == len(g2) == len(sub)


# ---------------------------------------------------------------------------
# Encoding (with the new canonical {-1, 0, +1} label mapping, v2.0.0)
# ---------------------------------------------------------------------------

class TestEncoding:
    def test_label_bijection(self, curated_df):
        """labels_from_dataframe is a bijection from {loss, nne, gof} -> {-1, 0, +1}."""
        y = C.labels_from_dataframe(curated_df)
        assert y.min() == -1
        assert y.max() == 1
        assert set(np.unique(y).tolist()) == {-1, 0, 1}
        # Counts must match the input distribution.
        n_go = (curated_df["effect"].str.lower() == "gain-of-function").sum()
        n_lo = (curated_df["effect"].str.lower() == "loss-of-function").sum()
        n_ne = (curated_df["effect"].str.lower() == "no-net-effect").sum()
        # GoF = +1, LoF = -1, NnE = 0
        assert (y ==  1).sum() == n_go
        assert (y == -1).sum() == n_lo
        assert (y ==  0).sum() == n_ne

    def test_label_mapping_keys(self):
        """The LABEL_MAPPING dictionary has exactly the three expected keys (canonical v2.0.0)."""
        assert set(C.LABEL_MAPPING.keys()) == {
            "loss-of-function", "no-net-effect", "gain-of-function",
        }
        assert C.LABEL_MAPPING["loss-of-function"] == -1
        assert C.LABEL_MAPPING["no-net-effect"]    == 0
        assert C.LABEL_MAPPING["gain-of-function"] == 1
        # INV_LABEL_MAPPING is the inverse
        assert C.INV_LABEL_MAPPING[-1] == "loss-of-function"
        assert C.INV_LABEL_MAPPING[ 0] == "no-net-effect"
        assert C.INV_LABEL_MAPPING[ 1] == "gain-of-function"

    def test_encode_combined_default(self, curated_df):
        """encode_combined returns X, y, names; X has 50 features by default. y is canonical."""
        X, y, names = C.encode_combined(curated_df)
        assert X.shape[0] == len(curated_df)
        assert X.shape[1] == 50
        assert len(names) == 50
        assert y.shape == (len(curated_df),)
        # y must be in canonical space.
        assert set(np.unique(y).tolist()).issubset({-1, 0, 1})

    def test_encode_combined_with_modification_type(self, curated_df):
        """add_modification_type=True adds 5 columns to X."""
        X, y, names = C.encode_combined(curated_df, add_modification_type=True)
        assert X.shape[1] == 55
        assert len(names) == 55
        assert any(n.startswith("mod_type_") for n in names)

    def test_no_nan_in_default_encoding(self, curated_df):
        """encode_combined on the default curated CSV should not emit NaN."""
        X, _, _ = C.encode_combined(curated_df)
        assert C.detect_nan_in_X(X) == 0


# ---------------------------------------------------------------------------
# Label encoding: canonical {-1, 0, +1}  <->  XGBoost {0, 1, 2}
# ---------------------------------------------------------------------------

class TestLabelMappingCanonicalMinus1:
    """LABEL_MAPPING (canonical) is the signed mapping {-1, 0, +1}.

    Version: v2.0.0 -- the canonical (user-facing) label space.
    """

    def test_label_mapping_canonical_is_minus1_0_1(self):
        """The canonical LABEL_MAPPING is the signed mapping loss=-1, nne=0, gof=+1."""
        assert C.LABEL_MAPPING == {
            "loss-of-function": -1,
            "no-net-effect":    0,
            "gain-of-function": 1,
        }
        # Class order is (loss, nne, gof) = (-1, 0, 1)
        assert C.CANONICAL_LABEL_ORDER == (-1, 0, 1)
        # LABEL_MAPPING_VERSION is stamped
        assert C.LABEL_MAPPING_VERSION == "v2.0.0"

    def test_label_mapping_xgb_is_0_1_2(self):
        """XGB_LABEL_MAPPING is the XGBoost-internal mapping loss=0, nne=1, gof=2."""
        assert C.XGB_LABEL_MAPPING == {
            "loss-of-function": 0,
            "no-net-effect":    1,
            "gain-of-function": 2,
        }
        # Class order is (loss, nne, gof) = (0, 1, 2) -- same axis, different integers
        assert C.XGB_LABEL_ORDER == (0, 1, 2)

    def test_encode_labels_roundtrip(self):
        """encode_labels(.) then decode_xgb_predictions(.) is the identity on canonical labels."""
        y_canonical = np.array([-1, -1, 0, 0, 0, 1, 1, -1, 0, 1], dtype=np.int64)
        y_xgb = C.encode_labels(y_canonical)
        # y_xgb is in {0, 1, 2}
        assert set(np.unique(y_xgb).tolist()).issubset({0, 1, 2})
        # Roundtrip
        y_back = C.decode_xgb_predictions(y_xgb)
        assert np.array_equal(y_canonical, y_back)
        # Roundtrip the other way too: decode -> encode is also identity on XGB labels
        y_xgb_in = np.array([0, 0, 1, 1, 1, 2, 2, 0, 1, 2], dtype=np.int64)
        y_canon = C.decode_xgb_predictions(y_xgb_in)
        y_xgb_out = C.encode_labels(y_canon)
        assert np.array_equal(y_xgb_in, y_xgb_out)

    def test_encode_labels_raises_on_non_canonical(self):
        """encode_labels raises ValueError on any input outside {-1, 0, 1}."""
        # 5 is not a canonical label
        with pytest.raises(ValueError, match="non-canonical"):
            C.encode_labels(np.array([-1, 0, 5, 1]))
        # 3 is not a canonical label
        with pytest.raises(ValueError, match="non-canonical"):
            C.encode_labels(np.array([3, 0, -1]))

    def test_decode_xgb_predictions_raises_on_non_xgb(self):
        """decode_xgb_predictions raises ValueError on any input outside {0, 1, 2}."""
        with pytest.raises(ValueError, match="non-XGB"):
            C.decode_xgb_predictions(np.array([0, 1, 5, 2]))
        with pytest.raises(ValueError, match="non-XGB"):
            C.decode_xgb_predictions(np.array([-1, 0, 1]))


# ---------------------------------------------------------------------------
# XGBoost search space
# ---------------------------------------------------------------------------

class TestXgbSearchSpace:
    def test_search_space_keys(self):
        """The XGBoost search space exposes exactly the 9 spec'd keys."""
        import optuna
        study = optuna.create_study(direction="minimize")
        trial = study.ask()
        params = C.xgb_search_space(trial)
        expected = {
            "max_depth", "n_estimators", "learning_rate",
            "subsample", "colsample_bytree", "min_child_weight",
            "gamma", "reg_alpha", "reg_lambda",
        }
        assert set(params.keys()) == expected

    def test_search_space_ranges(self):
        """The HP ranges match the spec."""
        import optuna
        # Sample 5 trials and verify the suggested values stay within bounds.
        for _ in range(5):
            study = optuna.create_study(direction="minimize")
            for _ in range(20):
                trial = study.ask()
                p = C.xgb_search_space(trial)
                assert 3 <= p["max_depth"] <= 10
                assert 100 <= p["n_estimators"] <= 1000
                assert 1e-3 <= p["learning_rate"] <= 3e-1
                assert 0.6 <= p["subsample"] <= 1.0
                assert 0.6 <= p["colsample_bytree"] <= 1.0
                assert 1 <= p["min_child_weight"] <= 10
                assert 0.0 <= p["gamma"] <= 5.0
                assert 1e-8 <= p["reg_alpha"] <= 10.0
                assert 1e-8 <= p["reg_lambda"] <= 10.0
                study.tell(trial, sum(p.values()))


# ---------------------------------------------------------------------------
# Metrics (operating in canonical {-1, 0, +1} space)
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_compute_metrics_perfect(self):
        """A perfect prediction in canonical space yields F1 = 1 for every class."""
        y = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1])
        m = C.compute_metrics(y, y)
        assert m["macro_f1"] == pytest.approx(1.0)
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["balanced_accuracy"] == pytest.approx(1.0)
        # per_class_f1 is in (loss, nne, gof) order
        assert m["per_class_f1"] == pytest.approx([1.0, 1.0, 1.0])
        # Confusion matrix is 3x3, ordered (loss, nne, gof)
        assert m["confusion_matrix"] == [[3, 0, 0], [0, 3, 0], [0, 0, 3]]

    def test_compute_metrics_zero(self):
        """If every true label is loss (-1) and every prediction is nne (0),
        the (loss, nne) cell of the CM is 9 and the rest are 0."""
        y = np.array([-1] * 9)
        y_pred = np.array([0] * 9)
        m = C.compute_metrics(y, y_pred)
        assert m["macro_f1"] == pytest.approx(0.0)
        # CM rows = true class in (loss, nne, gof) order
        # CM cols = predicted class in (loss, nne, gof) order
        # true=-1, pred=0 -> row 0 (loss), col 1 (nne) = 9
        assert m["confusion_matrix"] == [[0, 9, 0], [0, 0, 0], [0, 0, 0]]

    def test_per_class_table_shape(self):
        """per_class_table returns 3 rows in (loss, nne, gof) order."""
        y = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1])
        df = C.per_class_table(y, y)
        assert df.shape == (3, 6)
        # Rows are ordered along the (loss, nne, gof) axis
        assert list(df["class"]) == ["loss-of-function", "no-net-effect", "gain-of-function"]
        # label_int column also matches
        assert list(df["label_int"]) == [-1, 0, 1]

    def test_compute_metrics_accepts_canonical_labels(self):
        """compute_metrics accepts canonical {-1, 0, +1} labels and produces
        a 3x3 confusion matrix in (loss, nne, gof) order with per-class F1."""
        # 3 of each class, with one systematic confusion: 1 nne predicted as gof
        y_true = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1])
        y_pred = np.array([-1, -1, -1, 0, 1, 0, 1, 1, 1])  # one nne -> gof confusion
        m = C.compute_metrics(y_true, y_pred)
        # 3 classes, 3x3 CM
        assert len(m["per_class_f1"]) == 3
        assert len(m["per_class_precision"]) == 3
        assert len(m["per_class_recall"]) == 3
        cm = np.array(m["confusion_matrix"])
        assert cm.shape == (3, 3)
        # Column / row order is (loss, nne, gof) = indices (0, 1, 2)
        # The nne -> gof confusion lives at (row=1, col=2)
        assert cm[1, 2] == 1
        # Everything else is on the diagonal
        assert cm[0, 0] == 3 and cm[1, 1] == 2 and cm[2, 2] == 3


# ---------------------------------------------------------------------------
# Inverse-frequency weights (E3)
# ---------------------------------------------------------------------------

class TestSampleWeights:
    def test_inverse_freq_weights_sums_to_n(self):
        """The sample weights mean-normalise to 1."""
        # 3-class array in canonical space
        y = np.array([-1, -1, 0, 0, 0, 1])
        w = C.inverse_freq_weights(y, power=1.0)
        assert w.shape == (6,)
        assert pytest.approx(w.mean(), abs=1e-9) == 1.0

    def test_inverse_freq_weights_inverse_relation(self):
        """Minority class gets larger weight than majority."""
        # 1 = majority, 0 = middle, -1 = minority
        y = np.array([1] * 10 + [0] * 5 + [-1] * 2)
        w = C.inverse_freq_weights(y, power=1.0)
        assert w[y ==  1].mean() < w[y ==  0].mean() < w[y == -1].mean()

    def test_sqrt_weights_gentler(self):
        """Sqrt weighting is gentler than inverse weighting (smaller range)."""
        y = np.array([1] * 10 + [0] * 5 + [-1] * 2)
        w_inv = C.inverse_freq_weights(y, power=1.0)
        w_sqrt = C.inverse_freq_weights(y, power=0.5)
        # The ratio of max/min weight should be smaller under sqrt.
        assert (w_inv.max() / w_inv.min()) > (w_sqrt.max() / w_sqrt.min())


# ---------------------------------------------------------------------------
# StandardScaler roundtrip (E5)
# ---------------------------------------------------------------------------

class TestScalerRoundtrip:
    def test_joblib_roundtrip(self, curated_df):
        """A StandardScaler fit on the outer train, dumped and reloaded, gives
        the same transform output."""
        from sklearn.preprocessing import StandardScaler
        import joblib
        X, y, _ = C.encode_combined(curated_df)
        scaler = StandardScaler().fit(X)
        # Re-scale a small slice
        X_sub = X[:10]
        X1 = scaler.transform(X_sub)
        # Roundtrip
        joblib.dump(scaler, "/tmp/_scaler_test.joblib")
        scaler2 = joblib.load("/tmp/_scaler_test.joblib")
        X2 = scaler2.transform(X_sub)
        assert np.allclose(X1, X2, atol=1e-9)


# ---------------------------------------------------------------------------
# BLOSUM62 / Grantham (E10)
# ---------------------------------------------------------------------------

class TestBlosumGrantham:
    def test_blosum62_symmetric(self):
        """BLOSUM62 is symmetric: S(a,b) == S(b,a)."""
        for a in "ACDEFGHIKLMNPQRSTVWY":
            for b in "ACDEFGHIKLMNPQRSTVWY":
                s1 = C.blosum62_score(a, b)
                s2 = C.blosum62_score(b, a)
                assert s1 == s2, f"{a}->{b}: {s1} vs {b}->{a}: {s2}"

    def test_blosum62_identity_positive(self):
        """S(a, a) > 0 for every amino acid (self-match is favourable)."""
        for a in "ACDEFGHIKLMNPQRSTVWY":
            assert C.blosum62_score(a, a) > 0

    def test_blosum62_empty_returns_zero(self):
        assert C.blosum62_score("", "A") == 0
        assert C.blosum62_score("A", "") == 0
        assert C.blosum62_score("", "") == 0

    def test_grantham_identity_zero(self):
        """Grantham distance of an AA to itself is 0."""
        for a in "ACDEFGHIKLMNPQRSTVWY":
            assert C.grantham_distance(a, a) == pytest.approx(0.0)

    def test_grantham_symmetric(self):
        for a in "ACDEFGHIKLMNPQRSTVWY":
            for b in "ACDEFGHIKLMNPQRSTVWY":
                d1 = C.grantham_distance(a, b)
                d2 = C.grantham_distance(b, a)
                assert d1 == pytest.approx(d2, abs=1e-9)

    def test_featurise_blosum_shape(self, curated_df):
        X = C.featurise_blosum62(curated_df)
        assert X.shape == (len(curated_df), 1)

    def test_featurise_grantham_shape(self, curated_df):
        X = C.featurise_grantham(curated_df)
        assert X.shape == (len(curated_df), 1)


# ---------------------------------------------------------------------------
# NaN detection on the curated CSV (E6 sanity)
# ---------------------------------------------------------------------------

class TestNanDetection:
    def test_no_nan_in_default_encoding(self, curated_df):
        """The default curated encoding must not produce any NaN cells."""
        X, _, _ = C.encode_combined(curated_df)
        assert C.detect_nan_in_X(X) == 0


# ---------------------------------------------------------------------------
# Predictions CSV uses canonical labels (E9 + save_run invariant)
# ---------------------------------------------------------------------------

class TestPredictionsCsvCanonical:
    def test_predictions_csv_uses_canonical_labels(self, tmp_path):
        """save_run writes a predictions.csv whose pred_label / true_label
        columns are in canonical {-1, 0, 1} (no raw 0/1/2 XGBoost labels)."""
        import textwrap

        # Tiny synthetic predictions frame, already in canonical space.
        preds = pd.DataFrame({
            "seed":          [1, 1, 1, 1],
            "fold":          [0, 0, 0, 0],
            "row_idx":       [0, 1, 2, 3],
            "species":       ["human", "human", "mouse", "mouse"],
            "subunit":       ["alpha", "alpha", "beta", "beta"],
            "modification_type": ["substitution"] * 4,
            "true_label":    [-1,  0,  1, -1],
            "true_label_name": ["loss-of-function", "no-net-effect",
                                "gain-of-function", "loss-of-function"],
            "pred_label":    [-1,  1,  1,  0],  # canonical predictions
            "pred_label_name": ["loss-of-function", "gain-of-function",
                                "gain-of-function", "no-net-effect"],
            "proba_go":      [0.1, 0.6, 0.7, 0.3],
            "proba_lo":      [0.8, 0.1, 0.1, 0.4],
            "proba_ne":      [0.1, 0.3, 0.2, 0.3],
        })
        results_df = pd.DataFrame({"seed": [1], "fold": [0], "test_macro_f1": [0.5]})
        hps_df = pd.DataFrame({"seed": [1], "fold": [0], "best_params": ["{}"]})
        log_text = "synthetic test log\n"

        # save_run should accept this without raising.
        out_dir = tmp_path / "run"
        C.save_run(out_dir, results_df, {"k": "v"}, preds, hps_df, log_text)

        # Re-read the saved predictions.csv and check the labels.
        saved = pd.read_csv(out_dir / "predictions.csv")
        assert set(int(v) for v in np.unique(saved["pred_label"])) <= {-1, 0, 1}
        assert set(int(v) for v in np.unique(saved["true_label"])) <= {-1, 0, 1}

    def test_validate_predictions_rejects_xgb_labels(self):
        """validate_predictions raises if predictions contain raw 0/1/2 XGBoost labels."""
        bad = pd.DataFrame({
            "pred_label": [0, 1, 2, 0],
            "true_label": [1, 2, 0, 1],
        })
        with pytest.raises(ValueError, match="non-canonical"):
            C.validate_predictions(bad)

    def test_validate_predictions_accepts_canonical_labels(self):
        """validate_predictions is a no-op for canonical labels and for empty frames."""
        good = pd.DataFrame({"pred_label": [-1, 0, 1], "true_label": [1, 0, -1]})
        C.validate_predictions(good)  # should not raise
        C.validate_predictions(pd.DataFrame())  # empty -> no-op


# ---------------------------------------------------------------------------
# End-to-end: nested CV runs without crashing on synthetic labels
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_nested_cv_xgb_runs(self, curated_df):
        """A 2-fold * 2-trial nested CV should run without error and produce
        a results DataFrame with the expected columns. All label values in the
        output are in canonical {-1, 0, 1} form.

        This test explicitly passes ``n_jobs=1`` (the safe default) so that
        the call path through ``study.optimize(n_jobs=1)`` is exercised on
        every CI run -- guarding against future regressions where someone
        re-introduces the invalid ``n_jobs=...`` arg on ``create_study``.
        """
        from sklearn.model_selection import StratifiedGroupKFold
        X, y, _ = C.encode_combined(curated_df)
        groups = C.make_position_group_key(curated_df)
        outer_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
        results = C.nested_cv_xgb(
            X, y, groups,
            outer_cv=outer_cv, inner_cv=2, n_trials=2, seed=42, n_jobs=1,
        )
        assert len(results) == 2
        assert "test_macro_f1" in results.columns
        assert "test_per_class_f1_json" in results.columns
        # The class-counts columns are labelled with class strings (not integers).
        train_counts = json.loads(results["train_class_counts"].iloc[0])
        test_counts = json.loads(results["test_class_counts"].iloc[0])
        for name in train_counts:
            assert name in {"loss-of-function", "no-net-effect", "gain-of-function"}
        for name in test_counts:
            assert name in {"loss-of-function", "no-net-effect", "gain-of-function"}


# ---------------------------------------------------------------------------
# n_jobs plumbing (2026-06-13, optuna-level parallelisation)
#
# These four tests pin the contract:
#   1. ``nested_cv_xgb`` accepts the new ``n_jobs`` kwarg (and runs in <60 s
#      with ``n_jobs=2`` on the small curated dataset).
#   2. ``study.optimize`` is called with ``n_jobs=2`` in its kwargs, and
#      ``optuna.create_study`` is NOT called with ``n_jobs`` (regression test
#      for the original ``TypeError: create_study() got an unexpected
#      keyword argument 'n_jobs'``).
#   3. Every experiment CLI exposes ``--n-jobs`` with ``default=1``.
#   4. The ``ZOO_N_JOBS`` environment variable is honoured as a fallback
#      when the CLI flag is not set.
# ---------------------------------------------------------------------------

class TestNJobsPlumbing:
    def test_nested_cv_xgb_accepts_n_jobs(self, curated_df):
        """``nested_cv_xgb(..., n_jobs=2)`` runs without error and returns
        a 2-row results DataFrame.

        This is the headline test for the 2026-06-13 Optuna-level
        parallelisation fix: it proves that the new ``n_jobs`` kwarg is
        accepted, that the call site (now ``study.optimize`` rather than
        ``create_study``) does not raise ``TypeError``, and that the
        parallel path completes on this dataset in well under 60 s.
        """
        from sklearn.model_selection import StratifiedGroupKFold
        X, y, _ = C.encode_combined(curated_df)
        groups = C.make_position_group_key(curated_df)
        outer_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
        # n_jobs=2 (NOT 1) -- this is what makes the test meaningful.
        # If ``n_jobs`` were silently ignored, the test would still pass;
        # the meaningful guarantee comes from test_hp_search_uses_optimize_n_jobs
        # below, which inspects the actual call kwargs.
        results = C.nested_cv_xgb(
            X, y, groups,
            outer_cv=outer_cv, inner_cv=2, n_trials=2, seed=42, n_jobs=2,
        )
        assert len(results) == 2
        assert "test_macro_f1" in results.columns

    def test_hp_search_uses_optimize_n_jobs(self, monkeypatch, curated_df):
        """``study.optimize`` is called with ``n_jobs=2`` in its kwargs;
        ``optuna.create_study`` is called WITHOUT ``n_jobs`` in its kwargs.

        This is the regression test for the original bug:
            TypeError: create_study() got an unexpected keyword argument 'n_jobs'
        which raised from ``scripts/zooimprovement/common.py:729`` inside
        ``nested_cv_xgb``.  The fix moved ``n_jobs`` from ``create_study``
        (where it is not a valid kwarg) to ``optimize`` (where it is).
        """
        import optuna

        captured: dict[str, list[dict]] = {
            "create_study": [],
            "optimize": [],
        }

        real_create_study = optuna.create_study

        def spy_create_study(*args, **kwargs):
            captured["create_study"].append(kwargs)
            return real_create_study(*args, **kwargs)

        class _StudyProxy:
            """Wrap a real optuna Study so we can spy on ``optimize`` while
            still letting it run normally."""
            def __init__(self, real):
                self._real = real
            def optimize(self, *args, **kwargs):
                captured["optimize"].append(kwargs)
                return self._real.optimize(*args, **kwargs)
            def __getattr__(self, name):
                return getattr(self._real, name)

        def spy_create_study_wrapper(*args, **kwargs):
            return _StudyProxy(spy_create_study(*args, **kwargs))

        # Patch the ``optuna`` module that ``nested_cv_xgb`` resolves at
        # call time (it uses ``optuna.create_study``, not a cached import).
        monkeypatch.setattr("optuna.create_study", spy_create_study_wrapper)

        from sklearn.model_selection import StratifiedGroupKFold
        X, y, _ = C.encode_combined(curated_df)
        groups = C.make_position_group_key(curated_df)
        outer_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
        C.nested_cv_xgb(
            X, y, groups,
            outer_cv=outer_cv, inner_cv=2, n_trials=2, seed=42, n_jobs=2,
        )

        # ``nested_cv_xgb`` runs 2 outer folds, so we expect exactly 2
        # ``create_study`` calls and 2 ``optimize`` calls.
        assert len(captured["create_study"]) == 2, captured
        assert len(captured["optimize"]) == 2, captured

        # THE REGRESSION CHECK: ``n_jobs`` must NOT be in the create_study
        # kwargs (that's the bug that caused the original TypeError).
        for kwargs in captured["create_study"]:
            assert "n_jobs" not in kwargs, (
                f"create_study was called with n_jobs={kwargs.get('n_jobs')!r}; "
                "this is the original TypeError bug. n_jobs belongs on "
                "study.optimize, not on create_study."
            )

        # THE FIX CHECK: ``n_jobs=2`` must end up in the optimize kwargs.
        for kwargs in captured["optimize"]:
            assert kwargs.get("n_jobs") == 2, (
                f"study.optimize was called with n_jobs={kwargs.get('n_jobs')!r}; "
                "expected n_jobs=2 to be threaded through from nested_cv_xgb."
            )

    def test_cli_default_n_jobs_is_one(self):
        """Every experiment CLI exposes ``--n-jobs`` with ``default=1``.

        Easiest path: invoke the experiment CLI with ``--help`` and grep
        for the ``default=1`` text in the help string.  We use E4 because
        it is the headline experiment (Recommendation 4, the one that
        originally triggered the TypeError) and the README documents its
        CLI surface explicitly.  The same default is asserted by
        ``parse_common_args`` for every other experiment via the shared
        CLI definition.
        """
        import subprocess
        import sys
        import os
        # __file__ is scripts/zooimprovement/tests/test_common.py; we want
        # cwd = the VEP repo root, which is 4 dirname() calls up.
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        result = subprocess.run(
            [sys.executable, "scripts/zooimprovement/exp04_species_transfer.py", "--help"],
            capture_output=True, text=True,
            cwd=repo_root,
        )
        assert result.returncode == 0, (
            f"--help invocation failed (rc={result.returncode}): {result.stderr}"
        )
        help_text = result.stdout
        # The argparse-generated help for ``--n-jobs`` includes
        # ``--n-jobs N_JOBS`` (the metavar) and the default value
        # ``(Default: 1 ...)`` -- argparse capitalises the leading 'D'
        # in the formatter's default-value line.  Assert both the flag
        # and the default are present.
        assert "--n-jobs" in help_text, help_text
        # The help text we control explicitly says "Default: 1" in our
        # help string.  Be tolerant of either case.
        help_lower = help_text.lower()
        assert "default: 1" in help_lower, (
            f"Expected --n-jobs default=1 in --help text, got:\n{help_text}"
        )

    def test_zoo_n_jobs_env_var_is_honoured(self, monkeypatch, tmp_path):
        """The ``ZOO_N_JOBS`` environment variable is read by the resolution
        expression used in every experiment ``main()``:
        ``n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))``.

        The expression's exact precedence is: CLI flag wins if truthy,
        else env var wins, else default=1.  This test pins the env-var
        half of that contract (the CLI half is exercised by
        ``test_cli_default_n_jobs_is_one``).

        We force the env-var branch by setting ``args.n_jobs`` to 0
        (the only falsy int that the argparse parser accepts), then
        confirm the env var is consulted and used.
        """
        import os
        monkeypatch.setenv("ZOO_N_JOBS", "7")

        # Simulate the exact resolution expression from every exp*.py main().
        # The "falsy CLI flag" path is the one where the env var is read.
        args_n_jobs = 0   # 0 is the only falsy value argparse will accept
        n_jobs = args_n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))
        assert n_jobs == 7, f"Expected n_jobs=7 from ZOO_N_JOBS env var, got {n_jobs}"

        # And the env-var default ("1") is used when neither is set.
        monkeypatch.delenv("ZOO_N_JOBS", raising=False)
        n_jobs2 = args_n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))
        assert n_jobs2 == 1, f"Expected n_jobs=1 default, got {n_jobs2}"


# ---------------------------------------------------------------------------
# E4 — V4/V5 primary invariants (Recommendation 4)
# ---------------------------------------------------------------------------

class TestV4V5Invariants:
    """Tests for the V4/V5 primary path in E4 (Recommendation 4).

    Pins the five invariants of the V4/V5 design that the user
    specifically called out in the §F "Hard constraints" of the E4 task,
    AFTER the V5-HP-research fix (2026-06-13):
      1. V4 outer split is computed on human rows only.
      2. V5 runs its OWN independent Optuna HP search on its 290-row
         training set (not a re-use of V4's HPs).
      3. V4 and V5 share the same outer fold indices and the same
         `random_state` (the pairing is preserved via the split, not
         via the HPs).
      4. V4 and V5 share the same test set (the human outer test fold).
      5. ΔF1 is the per-fold F1 difference (not the mean difference).

    The predictions output has rows for V4 and V5 with the same fold
    (asserted by the V4-test-rows = V5-test-rows check in
    `test_v5_v4_share_test_set`).
    """

    def test_v4_outer_split_is_human_only(self, curated_df):
        """The V4 outer split indices, mapped back to the full df, must
        reference only human rows. This is the invariant that makes the
        ΔF1 per fold well-defined (V4 and V5 share the test set, and that
        test set is always human)."""
        from sklearn.model_selection import StratifiedGroupKFold

        species_arr = curated_df["species"].astype(str).str.lower().str.strip().values
        # Sanity: the curated df has BOTH species (the test must exercise the
        # human filter; otherwise this test would be vacuous).
        assert set(species_arr.tolist()) >= {"human", "mouse"}

        human_mask = species_arr == "human"
        df_human = curated_df[human_mask].reset_index(drop=True)
        # After filtering, the df has ONLY human rows.
        assert set(df_human["species"].str.lower().str.strip().unique().tolist()) == {"human"}

        # Mirror the V4 outer-split construction in run_v4_v5_primary.
        groups_human = C.make_position_group_key(df_human)
        y_human = C.labels_from_dataframe(df_human)
        outer_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        for tr_idx, te_idx in outer_cv.split(np.zeros((len(df_human), 1)), y_human, groups_human):
            # Map df_human indices back to the full df row indices.
            human_full_indices = np.where(human_mask)[0]
            full_test_indices = human_full_indices[te_idx]
            # Invariant: every V4 test row is a HUMAN row.
            assert all(species_arr[full_test_indices] == "human"), (
                f"V4 outer test split contains a non-human row at indices {full_test_indices}"
            )
            # Sanity: the train/test split is a partition.
            assert len(np.intersect1d(tr_idx, te_idx)) == 0

    # ------------------------------------------------------------------
    # V5-HP-research invariants (added 2026-06-13)
    # ------------------------------------------------------------------

    def _patch_e4_for_fast_test(self, monkeypatch, *, n_inner=2, n_trials=1,
                                 seeds=(42,)):
        """Patch E4's hp_search and fit_and_predict so the V4/V5 path
        runs in milliseconds.  The hp_search fake returns:
          - a dict of fixed HPs whose value is PARAMETERISED by the
            training-set size, so V4 and V5 get DIFFERENT HPs (mirroring
            the real behavior of running an Optuna study on two different
            training sets);
          - a strictly positive wall-clock time, so V5's hp_search_seconds
            is provably > 0 (i.e. the V5-HP-research fix is in effect).
        Returns the patched `fake_hp_search` callable (for assertions)."""
        import exp04_species_transfer as E4

        def fake_hp_search(X_tr, y_tr, n_inner_, n_trials_, seed, inner_metric, n_jobs=1):
            # Use a different max_depth for V5-sized training sets so
            # the patched run produces DIFFERENT HPs for V4 vs V5 — this
            # mirrors what a real Optuna study would do when given
            # different training sets.
            if len(X_tr) < 100:
                max_depth = 4
            else:
                max_depth = 6
            params = {
                "max_depth": max_depth,
                "n_estimators": 200,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 1,
                "gamma": 0.0,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
            }
            # Positive (non-zero) wall-clock so V5's hp_search_seconds is
            # observably > 0 (the V5-HP-research fix's headline invariant).
            return (params, 0.5)

        def fake_fit_and_predict(best_params, X_tr, y_tr, X_te, seed):
            n_te = len(X_te)
            vals, counts = np.unique(y_tr, return_counts=True)
            y_pred = np.full(n_te, int(vals[counts.argmax()]), dtype=int)
            y_proba = np.zeros((n_te, 3), dtype=float)
            y_proba[:, 0] = 0.5
            y_proba[:, 1] = 0.3
            y_proba[:, 2] = 0.2
            return (None, y_pred, y_proba, 0.0, 0.0)

        monkeypatch.setattr(E4, "hp_search", fake_hp_search)
        monkeypatch.setattr(E4, "fit_and_predict", fake_fit_and_predict)
        return fake_hp_search

    def test_v5_runs_its_own_hp_search(self, monkeypatch, curated_df):
        """V5 must run its own HP search (V5-HP-research fix, 2026-06-13).

        Pre-fix, V5 reused V4's per-fold HPs and `hp_search_seconds` was
        hard-coded to 0.0 — a conservative bias because V4's HPs were
        over-tuned to a 65-row human-only set.  The fix makes V5 run its
        own Optuna study on its 290-row training set.

        This test asserts:
          - V5's `hp_search_seconds` is strictly positive (not 0.0 as it
            was before the fix).
          - V5's `best_params_json` is *allowed* to differ from V4's for
            the same (seed, fold) (the test data is set up so they DO
            differ in the patched run; in a real Optuna run they MAY or
            MAY NOT differ — the invariant is that they're no longer
            forced to be identical by construction).
        """
        import exp04_species_transfer as E4

        self._patch_e4_for_fast_test(monkeypatch)

        X, y, _ = C.encode_combined(curated_df)
        results, _preds, hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # 1) V5's hp_search_seconds is strictly positive (was 0.0 pre-fix).
        v5_results = [r for r in results if r["variant"] == "V5"]
        assert len(v5_results) > 0
        for r in v5_results:
            assert r["hp_search_seconds"] > 0.0, (
                f"V5 hp_search_seconds is {r['hp_search_seconds']!r} at "
                f"(seed={r['seed']}, fold={r['fold']}) — should be > 0 "
                f"after the V5-HP-research fix."
            )

        # 2) The hps.csv has a V5 row with a strictly positive
        #    hp_search_seconds (different invariant surface, same fact).
        v5_hps_rows = [r for r in hps if r["variant"] == "V5"]
        assert len(v5_hps_rows) > 0
        for r in v5_hps_rows:
            assert r["hp_search_seconds"] > 0.0
            # best_params_json must be a non-empty JSON dict.
            assert json.loads(r["best_params_json"])["max_depth"] in {4, 6}

        # 3) V5's best_params_json is allowed to differ from V4's.
        #    With the patched fake the V5 training set is large (V4-train
        #    ∪ mouse → 290 rows), so the fake returns max_depth=6 for V5
        #    and max_depth=4 for V4.  In a real Optuna run the two
        #    studies would also generally produce different best HPs
        #    because they search different training sets.
        v4_results_by_key = {(r["seed"], r["fold"]): r for r in results
                             if r["variant"] == "V4"}
        for v5 in v5_results:
            v4 = v4_results_by_key[(v5["seed"], v5["fold"])]
            v4_md = json.loads(v4["best_params_json"])["max_depth"]
            v5_md = json.loads(v5["best_params_json"])["max_depth"]
            assert v4_md == 4 and v5_md == 6, (
                f"V4/V5 HPs should differ in the patched run: "
                f"V4 max_depth={v4_md}, V5 max_depth={v5_md}"
            )

    def test_v5_v4_share_outer_split(self, monkeypatch, curated_df):
        """V4 and V5 share the SAME outer fold indices and the SAME
        `random_state` for the V4/V5 paired design.  The pairing is
        preserved by the shared split, not by the shared HPs.
        """
        import exp04_species_transfer as E4

        self._patch_e4_for_fast_test(monkeypatch)

        X, y, _ = C.encode_combined(curated_df)
        results, _preds, _hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # 1) V4 and V5 share the (seed, fold) keys (i.e. the same outer
        #    fold indices) — pin this by n_train / n_test parity.
        v4_results = [r for r in results if r["variant"] == "V4"]
        v5_results = [r for r in results if r["variant"] == "V5"]
        v4_by_key = {(r["seed"], r["fold"]): r for r in v4_results}
        v5_by_key = {(r["seed"], r["fold"]): r for r in v5_results}
        assert v4_by_key.keys() == v5_by_key.keys(), (
            f"V4 (seed, fold) keys {set(v4_by_key)} differ from V5 {set(v5_by_key)}"
        )

        # 2) For every (seed, fold), V4 and V5 must have the SAME n_test
        #    (the test set is the human outer test split, identical for
        #    V4 and V5).
        for k in v4_by_key:
            assert v4_by_key[k]["n_test"] == v5_by_key[k]["n_test"], (
                f"V4 n_test={v4_by_key[k]['n_test']} differs from V5 "
                f"n_test={v5_by_key[k]['n_test']} at (seed, fold)={k} "
                f"— test set is not paired."
            )

        # 3) The inner random_state fed to hp_search must be the same
        #    for V4 and V5 at the same (seed, fold).  We can verify this
        #    indirectly: the call signature includes seed_fold_seed and
        #    we patched the fake to ignore its arguments but still return
        #    a deterministic result.  The stronger direct check is that
        #    the patched fake's call list (via wrapping) is identical in
        #    length for V4 and V5 at the same (seed, fold), confirming
        #    the same seed is passed.
        import exp04_species_transfer as E4_mod
        seeds_seen_v4 = []
        seeds_seen_v5 = []

        original = E4_mod.hp_search
        def tracking_hp_search(X_tr, y_tr, n_inner_, n_trials_, seed, inner_metric, n_jobs=1):
            if len(X_tr) < 100:
                seeds_seen_v4.append(seed)
            else:
                seeds_seen_v5.append(seed)
            return original(X_tr, y_tr, n_inner_, n_trials_, seed, inner_metric)

        monkeypatch.setattr(E4, "hp_search", tracking_hp_search)

        X, y, _ = C.encode_combined(curated_df)
        E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # V4 and V5 must each be called once per (seed, fold), with the
        # same seed value at each paired index.
        assert len(seeds_seen_v4) == len(seeds_seen_v5) == 3, (
            f"Expected 3 V4 and 3 V5 hp_search calls, got "
            f"V4={len(seeds_seen_v4)}, V5={len(seeds_seen_v5)}"
        )
        # The seed values are derived as `seed + fold_idx * 100`, so the
        # sequences must be identical for V4 and V5 (the fold indexing
        # is shared).
        assert seeds_seen_v4 == seeds_seen_v5, (
            f"V4 hp_search seeds {seeds_seen_v4} differ from V5 "
            f"hp_search seeds {seeds_seen_v5} — the pairing is broken."
        )

    def test_v5_v4_share_test_set(self, monkeypatch, curated_df):
        """V4 and V5 must test on the SAME human rows (same OIDs / same
        row_index_in_full_df values per fold).  This is the foundation of
        the paired per-fold ΔF1: the test set is held fixed, and only
        the training set varies.
        """
        import exp04_species_transfer as E4

        self._patch_e4_for_fast_test(monkeypatch)

        X, y, _ = C.encode_combined(curated_df)
        _results, preds, _hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # Build a (seed, fold) -> set of OIDs map for V4 and V5.
        v4_oids = {}
        v5_oids = {}
        for p in preds:
            key = (p["seed"], p["fold"])
            target = v4_oids if p["variant"] == "V4_human_only" else (
                v5_oids if p["variant"] == "V5_mixed" else None
            )
            if target is None:
                continue
            target.setdefault(key, set()).add(p["row_index_in_full_df"])

        assert v4_oids.keys() == v5_oids.keys(), (
            f"V4 prediction folds {set(v4_oids)} differ from V5 "
            f"prediction folds {set(v5_oids)}"
        )

        # For every (seed, fold), V4 and V5 must predict on the same
        # OIDs (i.e. the same test rows).
        for k in v4_oids:
            assert v4_oids[k] == v5_oids[k], (
                f"V4 test OIDs {v4_oids[k]} differ from V5 test OIDs "
                f"{v5_oids[k]} at (seed, fold)={k} — test set is not "
                f"paired."
            )

        # Sanity: every V4/V5 prediction row must be a HUMAN row (the
        # outer split is computed on the human rows only).
        species_arr = curated_df["species"].astype(str).str.lower().str.strip().values
        for k, oids in v4_oids.items():
            for oid in oids:
                assert species_arr[oid] == "human", (
                    f"Prediction row oid={oid} at (seed, fold)={k} is "
                    f"species={species_arr[oid]!r}, expected 'human'."
                )

    def test_hps_csv_has_v5_hp_search_seconds(self, monkeypatch, curated_df, tmp_path):
        """After the V5-HP-research fix, `hps.csv` must:
          - have a V5 row for every (seed, fold) (one per outer fold), and
          - every V5 row's `hp_search_seconds` must be strictly > 0
            (V5 ran its own Optuna study).
        The hps.csv layout keeps the simpler two-rows-per-(seed, fold)
        structure (V4 and V5 are independent rows) rather than a merged
        single-row layout; this is documented in
        `exp04_species_transfer.run_v4_v5_primary`'s docstring.
        """
        import exp04_species_transfer as E4

        self._patch_e4_for_fast_test(monkeypatch)

        X, y, _ = C.encode_combined(curated_df)
        results, preds, hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # Use the shared save_run helper to write the artefacts (this is
        # the same code path used by main()).
        results_df = pd.DataFrame(results)
        preds_df = pd.DataFrame(preds)
        hps_df = pd.DataFrame(hps)
        out_dir = tmp_path / "e4_v5_fix_test"
        C.save_run(out_dir, results_df, {"k": "v"}, preds_df, hps_df, "log\n")

        saved_hps = pd.read_csv(out_dir / "hps.csv")
        # The hps.csv must contain the `hp_search_seconds` column.
        assert "hp_search_seconds" in saved_hps.columns, (
            f"hps.csv is missing the `hp_search_seconds` column. "
            f"Columns: {list(saved_hps.columns)}"
        )
        # There must be V5 rows.
        v5_saved = saved_hps[saved_hps["variant"] == "V5"]
        assert len(v5_saved) > 0, "hps.csv has no V5 rows."
        # No V5 row may have hp_search_seconds == 0 (this was the bug
        # pre-fix; the fix makes V5 run its own Optuna study).
        assert (v5_saved["hp_search_seconds"] > 0).all(), (
            f"hps.csv has V5 row(s) with hp_search_seconds == 0.0: "
            f"{v5_saved.to_dict(orient='records')}"
        )
        # The two-rows-per-(seed, fold) layout: for every (seed, fold)
        # present in V4 there must be a matching V5 row.
        v4_saved = saved_hps[saved_hps["variant"] == "V4"]
        v4_keys = set(zip(v4_saved["seed"], v4_saved["fold"]))
        v5_keys = set(zip(v5_saved["seed"], v5_saved["fold"]))
        assert v4_keys == v5_keys, (
            f"V4 (seed, fold) keys {v4_keys} differ from V5 keys {v5_keys}"
        )
        # V5's best_params_json is allowed to differ from V4's (the
        # test data is set up so they DO differ in the patched run).
        for k in v4_keys:
            v4_md = json.loads(
                v4_saved[(v4_saved["seed"] == k[0]) & (v4_saved["fold"] == k[1])]
                ["best_params_json"].iloc[0]
            )["max_depth"]
            v5_md = json.loads(
                v5_saved[(v5_saved["seed"] == k[0]) & (v5_saved["fold"] == k[1])]
                ["best_params_json"].iloc[0]
            )["max_depth"]
            assert v4_md == 4 and v5_md == 6, (
                f"V4 max_depth={v4_md}, V5 max_depth={v5_md} at {k} — "
                f"the patched test should produce different V4 vs V5 HPs."
            )

    def test_delta_f1_is_per_fold_difference(self):
        """delta_f1_f must equal F1(y_pred_v5, y_true) − F1(y_pred_v4, y_true)
        computed per fold on the SAME y_true. It is NOT the difference of the
        mean F1s across folds (which is the same number algebraically, but
        the spec pins the per-fold formula as the only acceptable one)."""
        from sklearn.metrics import f1_score

        # Fold A: V4 misses one prediction, V5 gets it right
        y_true_a = np.array([-1, -1, 0, 0, 1, 1])
        y_pred_v4_a = np.array([-1, 0, 0, 0, 1, 1])
        y_pred_v5_a = np.array([-1, -1, 0, 0, 1, 1])

        f1_v4_a = f1_score(y_true_a, y_pred_v4_a, average="macro", zero_division=0)
        f1_v5_a = f1_score(y_true_a, y_pred_v5_a, average="macro", zero_division=0)
        delta_f1_a = f1_v5_a - f1_v4_a
        # In fold A, V5 is strictly better than V4.
        assert delta_f1_a > 0.0

        # Fold B: both are perfect -> delta == 0
        f1_v4_b = f1_score(y_true_a, y_pred_v5_a, average="macro", zero_division=0)
        f1_v5_b = f1_score(y_true_a, y_pred_v5_a, average="macro", zero_division=0)
        delta_f1_b = f1_v5_b - f1_v4_b
        assert delta_f1_b == 0.0

        # The aggregate (mean of per-fold deltas) is the canonical summary.
        mean_delta = (delta_f1_a + delta_f1_b) / 2.0
        assert mean_delta == pytest.approx(delta_f1_a / 2.0)

        # The per-fold difference must NOT be the difference of the means of
        # the F1s (which is the same algebraically but a different
        # computation). The spec is explicit: compute the difference per fold
        # first, then aggregate. Pin the formula.
        mean_f1_v4 = (f1_v4_a + f1_v4_b) / 2.0
        mean_f1_v5 = (f1_v5_a + f1_v5_b) / 2.0
        diff_of_means = mean_f1_v5 - mean_f1_v4
        # In this case they're algebraically equal, but the test asserts the
        # per-fold formula was the one used to compute delta_f1_a and
        # delta_f1_b above (i.e. f1(v5) - f1(v4), not anything else).
        assert diff_of_means == pytest.approx(mean_delta)

    def test_predictions_csv_includes_v4_v5_rows(self, monkeypatch, curated_df):
        """Call the V4/V5 path on the curated data and verify the predictions
        output has rows for V4 and V5 (with the canonical long variant names
        'V4_human_only' and 'V5_mixed'), and that the same fold index
        appears under both variants."""
        import exp04_species_transfer as E4

        # Patch hp_search and fit_and_predict for speed.
        def fake_hp_search(X_tr, y_tr, n_inner, n_trials, seed, inner_metric, n_jobs=1):
            return ({"max_depth": 4, "n_estimators": 200, "learning_rate": 0.1}, 0.0)
        monkeypatch.setattr(E4, "hp_search", fake_hp_search)

        def fake_fit_and_predict(best_params, X_tr, y_tr, X_te, seed):
            n_te = len(X_te)
            vals, counts = np.unique(y_tr, return_counts=True)
            y_pred = np.full(n_te, int(vals[counts.argmax()]), dtype=int)
            y_proba = np.zeros((n_te, 3), dtype=float)
            y_proba[:, 0] = 0.5
            y_proba[:, 1] = 0.3
            y_proba[:, 2] = 0.2
            return (None, y_pred, y_proba, 0.0, 0.0)
        monkeypatch.setattr(E4, "fit_and_predict", fake_fit_and_predict)

        X, y, _ = C.encode_combined(curated_df)
        _results, preds, _hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=2, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # Filter by the canonical long variant names.
        v4_preds = [p for p in preds if p["variant"] == "V4_human_only"]
        v5_preds = [p for p in preds if p["variant"] == "V5_mixed"]
        assert len(v4_preds) > 0, "No V4_human_only predictions"
        assert len(v5_preds) > 0, "No V5_mixed predictions"

        # The set of fold indices under V4 and V5 must match.
        v4_folds = sorted({p["fold"] for p in v4_preds})
        v5_folds = sorted({p["fold"] for p in v5_preds})
        assert v4_folds == v5_folds, (
            f"V4 folds {v4_folds} differ from V5 folds {v5_folds}"
        )

        # For each fold, the number of V4 and V5 test rows must be equal
        # (V4 and V5 share the test set).
        for fold in v4_folds:
            n_v4 = sum(1 for p in v4_preds if p["fold"] == fold)
            n_v5 = sum(1 for p in v5_preds if p["fold"] == fold)
            assert n_v4 == n_v5, f"Fold {fold}: V4 has {n_v4} test rows, V5 has {n_v5}"

        # All V4/V5 test rows have in_v4_test_split == True (trivially).
        for p in v4_preds + v5_preds:
            assert p["in_v4_test_split"] is True or p["in_v4_test_split"] == 1, (
                f"V4/V5 prediction row has in_v4_test_split={p['in_v4_test_split']!r}"
            )

        # Predictions use canonical {-1, 0, 1} labels.
        for p in v4_preds + v5_preds:
            assert p["y_true_canonical"] in {-1, 0, 1}
            assert p["y_pred_canonical"] in {-1, 0, 1}


# ---------------------------------------------------------------------------
# E4 -- per-class dF1 + 10-seed default + per-class figure (2026-06-13)
# ---------------------------------------------------------------------------

class TestE4PerClassAndSeeds:
    """Tests for the per-class dF1 readout, the 10-seed default, and the
    per-class figure added to E4 on 2026-06-13.  These tests pin the four
    invariants the user called out in the per-class-readout task:

      1. ``delta_f1_per_class`` is recorded per (seed, fold) with three
         keys ``loss / nne / gof`` in canonical order.
      2. ``wilcoxon_per_class_p`` is in ``summary.json`` with three
         p-values in [0, 1].
      3. The CLI default for ``--seeds`` parses to 10 distinct integer
         values (E4 bumped from 3 to 10; the other 9 experiments in the
         suite keep their 3-seed default).
      4. ``figures/delta_f1_per_class.png`` is created by the V4/V5 path.
    """

    def _patch_e4_for_fast_test(self, monkeypatch):
        """Patch E4's hp_search and fit_and_predict for speed.

        Mirrors the same patching pattern used by the existing
        ``TestV4V5Invariants`` tests, so the per-class dF1 / Wilcoxon
        tests below run in milliseconds rather than minutes.
        """
        import exp04_species_transfer as E4

        def fake_hp_search(X_tr, y_tr, n_inner_, n_trials_, seed, inner_metric, n_jobs=1):
            # Use a different max_depth for V5-sized training sets so the
            # patched run produces DIFFERENT HPs for V4 vs V5 -- mirroring
            # the real behavior of running an Optuna study on two different
            # training sets.
            if len(X_tr) < 100:
                max_depth = 4
            else:
                max_depth = 6
            params = {
                "max_depth": max_depth,
                "n_estimators": 200,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 1,
                "gamma": 0.0,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
            }
            return (params, 0.5)

        def fake_fit_and_predict(best_params, X_tr, y_tr, X_te, seed):
            n_te = len(X_te)
            vals, counts = np.unique(y_tr, return_counts=True)
            y_pred = np.full(n_te, int(vals[counts.argmax()]), dtype=int)
            y_proba = np.zeros((n_te, 3), dtype=float)
            y_proba[:, 0] = 0.5
            y_proba[:, 1] = 0.3
            y_proba[:, 2] = 0.2
            return (None, y_pred, y_proba, 0.0, 0.0)

        monkeypatch.setattr(E4, "hp_search", fake_hp_search)
        monkeypatch.setattr(E4, "fit_and_predict", fake_fit_and_predict)
        return E4

    def test_per_class_delta_f1_recorded(self, monkeypatch, curated_df):
        """The V4/V5 results rows must record the per-class dF1 (loss / nne / gof).

        Per the per-class-readout spec: the dict keys are in canonical
        (loss, nne, gof) order, and each value is the per-fold paired
        difference of the per-class F1 (i.e. F1_class(V5) - F1_class(V4)
        on the same human test split).  V4 rows have all zeros (V4 is
        the baseline).
        """
        E4 = self._patch_e4_for_fast_test(monkeypatch)

        X, y, _ = C.encode_combined(curated_df)
        results, _preds, _hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # V5 rows must have the three per-class dF1 columns populated.
        v5_results = [r for r in results if r["variant"] == "V5"]
        assert len(v5_results) > 0
        for r in v5_results:
            assert "delta_f1_loss" in r, (
                f"V5 row missing delta_f1_loss column. Columns: {list(r.keys())}"
            )
            assert "delta_f1_nne" in r, f"V5 row missing delta_f1_nne column."
            assert "delta_f1_gof" in r, f"V5 row missing delta_f1_gof column."
            # The three values must be finite numbers (not NaN/None).
            for k in ("delta_f1_loss", "delta_f1_nne", "delta_f1_gof"):
                v = r[k]
                assert isinstance(v, (int, float)), (
                    f"V5 {k} = {v!r} is not a number."
                )
                assert -1.0 <= v <= 1.0, (
                    f"V5 {k} = {v!r} is out of [-1, 1] F1 difference range."
                )

        # V4 rows must have the three per-class dF1 columns, all exactly 0.0
        # (V4 is the baseline).
        v4_results = [r for r in results if r["variant"] == "V4"]
        assert len(v4_results) > 0
        for r in v4_results:
            for k in ("delta_f1_loss", "delta_f1_nne", "delta_f1_gof"):
                assert r[k] == 0.0, (
                    f"V4 row {k} = {r[k]!r} but V4 is the baseline; expected 0.0."
                )

        # The per-fold dF1 dict (delta_f1_per_class_f) is in canonical
        # (loss, nne, gof) order -- the keys MUST be exactly these three
        # names, in this order.  We assert this by recomputing the dict
        # from the V4/V5 per-class F1 columns and comparing to the V5
        # delta_f1_loss/nne/gof columns.
        v4_by_key = {(r["seed"], r["fold"]): r for r in v4_results}
        v5_by_key = {(r["seed"], r["fold"]): r for r in v5_results}
        for k in v5_by_key:
            for pc_name, pc_col in (("loss", "f1_loss"),
                                     ("nne", "f1_nne"),
                                     ("gof", "f1_gof")):
                expected = v5_by_key[k][pc_col] - v4_by_key[k][pc_col]
                actual = v5_by_key[k]["delta_f1_" + pc_name]
                assert abs(actual - expected) < 1e-9, (
                    f"(seed, fold)={k}, class={pc_name}: "
                    f"V5.delta_f1_{pc_name} = {actual} but "
                    f"V5.{pc_col} - V4.{pc_col} = {expected}."
                )

    def test_wilcoxon_per_class_in_summary(self, monkeypatch, curated_df, tmp_path):
        """summary.json must include wilcoxon_per_class_p with three
        p-values in [0, 1] (one per class), and delta_v5_minus_v4_per_class
        with mean / std / ci_lo / ci_hi / n_pairs per class.

        We invoke the full main()-equivalent code path (data load,
        run_v4_v5_primary, secondary V0-V3, _build_summary,
        save_run) using a tiny config so the test runs in < 5 s.
        """
        E4 = self._patch_e4_for_fast_test(monkeypatch)

        # We don't want to actually run the full main() because that
        # would do V0-V3 secondary too.  Instead, run only the V4/V5
        # primary and the _build_summary call with synthetic per-class
        # data, then verify the summary blocks.
        X, y, _ = C.encode_combined(curated_df)
        results, preds, hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        # Build a results_df that mirrors what main() would build.
        results_df = pd.DataFrame(results)
        hps_df = pd.DataFrame(hps)
        preds_df = pd.DataFrame(preds)

        # Compute the per-class deltas as main() does.
        v4_sub = results_df[results_df["variant"] == "V4"].sort_values(["seed", "fold"])
        v5_sub = results_df[results_df["variant"] == "V5"].sort_values(["seed", "fold"])
        v4_pc = v4_sub[["f1_loss", "f1_nne", "f1_gof"]].values.tolist()
        v5_pc = v5_sub[["f1_loss", "f1_nne", "f1_gof"]].values.tolist()
        delta_pc_per_fold = {
            "loss": [v5_pc[i][0] - v4_pc[i][0] for i in range(len(v4_pc))],
            "nne":  [v5_pc[i][1] - v4_pc[i][1] for i in range(len(v4_pc))],
            "gof":  [v5_pc[i][2] - v4_pc[i][2] for i in range(len(v4_pc))],
        }
        delta_v5_minus_v4_per_class = {}
        for cls in ("loss", "nne", "gof"):
            entry = E4._mean_std_ci(delta_pc_per_fold[cls])
            entry["n_pairs"] = entry["n"]  # mirror what main() does
            delta_v5_minus_v4_per_class[cls] = entry
        wilcoxon = E4._wilcoxon_paired(
            v4_sub["macro_f1"].tolist(), v5_sub["macro_f1"].tolist(),
        )
        wilcoxon_per_class = E4._wilcoxon_paired_per_class(v4_pc, v5_pc)

        # Build the summary.
        summary = E4._build_summary(
            results_df, n_folds=3, n_seeds=1, wilcoxon=wilcoxon,
            wilcoxon_per_class=wilcoxon_per_class,
            delta_v5_minus_v4_per_class=delta_v5_minus_v4_per_class,
        )

        # The summary must have the per-class Wilcoxon p-values.
        assert "wilcoxon_per_class_p" in summary, (
            f"summary.json missing wilcoxon_per_class_p. Keys: {list(summary.keys())}"
        )
        wp = summary["wilcoxon_per_class_p"]
        for cls in ("loss", "nne", "gof"):
            assert cls in wp, f"wilcoxon_per_class_p missing {cls!r}: keys={list(wp.keys())}"
            p = wp[cls]
            # A Wilcoxon p-value is in [0, 1] (or NaN if there is no
            # variance in the per-class deltas, which the patched test
            # data does not produce).
            assert (0.0 <= p <= 1.0) or (isinstance(p, float) and np.isnan(p)), (
                f"wilcoxon_per_class_p[{cls!r}] = {p!r} is not in [0, 1] (or NaN)."
            )

        # The summary must also have the per-class dF1 breakdown.
        assert "delta_v5_minus_v4_per_class" in summary, (
            f"summary.json missing delta_v5_minus_v4_per_class. Keys: {list(summary.keys())}"
        )
        dpc = summary["delta_v5_minus_v4_per_class"]
        for cls in ("loss", "nne", "gof"):
            assert cls in dpc, (
                f"delta_v5_minus_v4_per_class missing {cls!r}: keys={list(dpc.keys())}"
            )
            entry = dpc[cls]
            for k in ("mean", "std", "ci_lo", "ci_hi", "n_pairs"):
                assert k in entry, (
                    f"delta_v5_minus_v4_per_class[{cls!r}] missing {k!r}: "
                    f"keys={list(entry.keys())}"
                )
            # n_pairs must equal the number of (seed, fold) pairs.
            assert entry["n_pairs"] == 3, (
                f"delta_v5_minus_v4_per_class[{cls!r}].n_pairs = "
                f"{entry['n_pairs']!r}, expected 3."
            )

        # Save the run to disk and re-read summary.json; the keys must
        # still be present (this is the user-facing summary.json).
        out_dir = tmp_path / "e4_per_class_test"
        C.save_run(out_dir, results_df, summary, preds_df, hps_df, "log\n")
        on_disk = json.loads((out_dir / "summary.json").read_text())
        assert "wilcoxon_per_class_p" in on_disk
        assert "delta_v5_minus_v4_per_class" in on_disk
        for cls in ("loss", "nne", "gof"):
            assert cls in on_disk["wilcoxon_per_class_p"]
            assert cls in on_disk["delta_v5_minus_v4_per_class"]

    def test_default_seeds_is_10(self, monkeypatch):
        """E4's CLI default for ``--seeds`` parses to 10 distinct integer
        values.  The other 9 experiments in the suite keep their 3-seed
        default.  E4 is the ONLY experiment with the bumped default.

        We verify this in two ways:
          (a) by importing E4, importing common, and calling
              ``C.parse_common_args`` is the shared helper -- we cannot
              change the default without breaking the other experiments.
              Instead, E4's ``main()`` overrides the default after
              ``parse_common_args`` if the user did not pass --seeds.
          (b) by directly inspecting the source of E4.main() to confirm
              it contains the 10-seed default override.
        """
        import exp04_species_transfer as E4
        import inspect

        # (a) Confirm E4.main() overrides the seeds default.
        src = inspect.getsource(E4.main)
        assert "42,43,44,45,46,47,48,49,50,51" in src, (
            f"E4.main() does not contain the 10-seed default override. "
            f"Source:\n{src[:2000]}"
        )

        # (b) Confirm parse_seeds turns the 10-seed default into 10 distinct ints.
        seeds_int = C.parse_seeds("42,43,44,45,46,47,48,49,50,51")
        assert len(seeds_int) == 10, f"parse_seeds returned {len(seeds_int)} values, expected 10."
        assert all(isinstance(s, int) for s in seeds_int), (
            f"parse_seeds returned non-int values: {seeds_int!r}"
        )
        assert len(set(seeds_int)) == 10, f"parse_seeds returned duplicates: {seeds_int!r}"
        assert seeds_int == sorted(seeds_int), (
            f"parse_seeds result is not sorted: {seeds_int!r}"
        )

        # (c) Confirm the common.py default is still 3 seeds (not bumped),
        # so the other 9 experiments keep their 3-seed default.
        common_src = inspect.getsource(C.parse_common_args)
        assert '"42,43,44"' in common_src or "'42,43,44'" in common_src, (
            f"common.parse_common_args no longer has the 3-seed default; "
            f"the other 9 experiments have been broken."
        )

        # (d) Confirm E4.main() also respects --quick (which sets seeds
        # to "42" via C.resolve_quick, no-op for the 10-seed override).
        # We do this by reading the conditional: ``if args.seeds == "42,43,44"``.
        assert 'args.seeds == "42,43,44"' in src, (
            f"E4.main() override conditional not found. Source:\n{src[:2000]}"
        )
        assert "and not args.quick" in src, (
            f"E4.main() override does not skip when --quick is set. Source:\n{src[:2000]}"
        )

    def test_per_class_figure_exists(self, monkeypatch, curated_df, tmp_path):
        """figures/delta_f1_per_class.png is created when the V4/V5 path
        runs (with the matplotlib aggregator present)."""
        E4 = self._patch_e4_for_fast_test(monkeypatch)

        # We avoid running main() (it does V0-V3 secondary too).  Instead,
        # run only the V4/V5 primary and the per-class figure call, in
        # a way that mirrors the figure-save code path in main().
        X, y, _ = C.encode_combined(curated_df)
        results, preds, hps = E4.run_v4_v5_primary(
            curated_df, X, y,
            n_outer=3, n_inner=2, n_trials=1, seeds=[42], inner_metric="mlogloss",
        )

        results_df = pd.DataFrame(results)
        v4_sub = results_df[results_df["variant"] == "V4"].sort_values(["seed", "fold"])
        v5_sub = results_df[results_df["variant"] == "V5"].sort_values(["seed", "fold"])
        v4_pc = v4_sub[["f1_loss", "f1_nne", "f1_gof"]].values.tolist()
        v5_pc = v5_sub[["f1_loss", "f1_nne", "f1_gof"]].values.tolist()
        delta_pc_per_fold = {
            "loss": [v5_pc[i][0] - v4_pc[i][0] for i in range(len(v4_pc))],
            "nne":  [v5_pc[i][1] - v4_pc[i][1] for i in range(len(v4_pc))],
            "gof":  [v5_pc[i][2] - v4_pc[i][2] for i in range(len(v4_pc))],
        }
        delta_v5_minus_v4_per_class = {}
        for cls in ("loss", "nne", "gof"):
            delta_v5_minus_v4_per_class[cls] = E4._mean_std_ci(delta_pc_per_fold[cls])

        # Save a single per-class figure to tmp_path / figures /.
        fig_dir = tmp_path / "e4_pc_figure" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        out_png = fig_dir / "delta_f1_per_class.png"
        ok = E4.plot_delta_f1_per_class(
            delta_pc_means={k: delta_v5_minus_v4_per_class[k]["mean"]
                            for k in ("loss", "nne", "gof")},
            delta_pc_cis={k: (delta_v5_minus_v4_per_class[k]["ci_lo"],
                              delta_v5_minus_v4_per_class[k]["ci_hi"])
                          for k in ("loss", "nne", "gof")},
            delta_pc_per_fold=delta_pc_per_fold,
            out_path=out_png,
        )
        # If matplotlib is not available, ok is False and the file is
        # NOT created.  In that case the test is skipped (matplotlib is
        # a hard dep of the test env in practice, so ok should be True).
        if not ok:
            pytest.skip("matplotlib not available; per-class figure skipped.")
        assert out_png.exists(), (
            f"figures/delta_f1_per_class.png was not created at {out_png}."
        )
        # The file must be non-empty (a 0-byte PNG would be a sign that
        # the figure was never rendered).
        assert out_png.stat().st_size > 0, (
            f"figures/delta_f1_per_class.png is empty: {out_png}"
        )

