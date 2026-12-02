"""Do today's features reproduce the archived runs, fold by fold?

Each archived cell stores one joblib model per (condition, fold, seed) together
with the metrics that model produced. Feeding today's feature matrix to a stored
model and landing on the stored confusion matrix is an end-to-end check of the
feature definitions: a changed AA-index table, BLOSUM matrix, structural parse,
imputation rule or column order moves the predictions.

Usage:
    python scripts/verify_features_against_runs.py [--results DIR] [--rows N]
"""

from __future__ import annotations

import argparse
import ast
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_RESULTS = Path(
    "/run/media/alex/DiskTwo/EXPERIMENTAL_RESULTS/VEP/results/zooimprovement_hpc_v3"
)

CASES = [
    ("combined", "catboost"),
    ("combined", "logistic_regression"),
    ("combined", "xgboost"),
    ("combined", "knn"),
    ("combined", "random_forest"),
    ("ordinal", "logistic_regression"),
    ("onehot", "knn"),
    ("fullseq", "logistic_regression"),
]


def _install_pickle_compat() -> None:
    """Alias the pre-rename package path so archived joblib models can be opened.

    The saved models reference ``vep.training.v3.*``, which no longer exists.
    """
    import vep.training.cross_validation as cv
    import vep.training.model_registry as mr
    import vep.training.pipelines as pl
    import vep.training.sample_weights as sw

    pkg = types.ModuleType("vep.training.v3")
    pkg.__path__ = []  # type: ignore[attr-defined]
    pkg.__dict__.update(
        {"cross_validation": cv, "model_registry": mr, "pipelines": pl, "sample_weights": sw}
    )
    sys.modules["vep.training.v3"] = pkg
    sys.modules["vep.training.v3.cross_validation"] = cv
    sys.modules["vep.training.v3.model_registry"] = mr
    sys.modules["vep.training.v3.pipelines"] = pl
    sys.modules["vep.training.v3.sample_weights"] = sw

    # The CatBoost wrapper used to be called _V3CatBoostClassifier; the pickles
    # reference that name, the current class is _CatBoostClassifier.
    if not hasattr(mr, "_V3CatBoostClassifier") and hasattr(mr, "_CatBoostClassifier"):
        mr._V3CatBoostClassifier = mr._CatBoostClassifier  # type: ignore[attr-defined]


def _stored_cm(row) -> np.ndarray:
    value = row.confusion_matrix
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return np.asarray(value, dtype=int)


def _predict_canonical(model, X, model_name: str) -> np.ndarray:
    from vep.training.cross_validation import _unremap_labels_for_model

    pred = np.asarray(model.predict(X))
    if model_name == "xgboost":
        pred = _unremap_labels_for_model(pred.astype(np.int64), "xgboost")
    return pred


def check_cell(results: Path, pdb: str, encoding: str, model_name: str, df, X, y, groups, n_rows: int):
    from vep.training.cross_validation import compute_metrics

    cell = (
        results
        / "species_transfer"
        / pdb
        / f"v3_hpc_species_ssp_{encoding}_{model_name}_seeds1_10"
    )
    if not cell.is_dir():
        return None, f"{encoding}/{model_name}: missing cell"

    table = pd.read_csv(cell / "results.csv")
    table = table[table.condition == "human_only"].head(n_rows)

    species = np.asarray(df["species"].astype(str).str.lower())
    human = species == "human"
    X_h, y_h = X[human], y[human]

    matches = 0
    details = []
    for _i, row in table.iterrows():
        seed_raw, fold = int(row.seed), int(row.fold)
        base = seed_raw // 1000
        if groups is not None:
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=base)
            splits = list(splitter.split(X_h, y_h, groups=groups[human]))
        else:
            splitter = StratifiedKFold(5, shuffle=True, random_state=base)
            splits = list(splitter.split(X_h, y_h))
        _tr, te = splits[fold]

        files = sorted(
            (cell / "models").glob(f"human_only_fold{fold}_{model_name}_seed{seed_raw}_*.joblib")
        )
        if not files:
            details.append(f"seed {base} fold {fold}: no saved model")
            continue

        model = joblib.load(files[0])
        pred = _predict_canonical(model, X_h[te], model_name)
        got = np.asarray(compute_metrics(y_h[te], pred)["confusion_matrix"])
        want = _stored_cm(row)
        if np.array_equal(got, want):
            matches += 1
        else:
            label_mix = np.asarray(got).sum(axis=1).tolist()
            details.append(
                f"seed {base} fold {fold}: test labels {label_mix}, "
                f"stored CM {want.tolist()} -> today {got.tolist()}"
            )

    return (matches, len(table), details), None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    ap.add_argument("--rows", type=int, default=5, help="folds per cell to check")
    ap.add_argument("--pdb", default="6BQN", help="structural template to verify (6BQN, 6WTH, 6WTH_6BQN)")
    args = ap.parse_args()

    # The feature extractor reads the template from the environment at import.
    import os

    os.environ["PDB_ID"] = args.pdb

    results = Path(args.results)
    if not results.is_dir():
        print(f"results tree not available: {results}")
        return 2

    _install_pickle_compat()

    from vep.data.loader import load_mutation_data
    from vep.training.runner import _encode_features, _select_groups

    df = load_mutation_data(source="curated")
    groups = _select_groups(df, "position_ssp")

    cache: dict[str, tuple] = {}
    total_ok = total = 0
    names: list = []
    for encoding, model_name in CASES:
        if encoding not in cache:
            X, y, names = _encode_features(df, encoding)
            cache[encoding] = (np.asarray(X, dtype=float), np.asarray(y), names)
        X, y, names = cache[encoding]
        try:
            outcome, err = check_cell(
                results, args.pdb, encoding, model_name, df, X, y, groups, args.rows
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            outcome, err = None, f"{encoding}/{model_name}: {type(exc).__name__}: {exc}"
        if outcome is None:
            print(f"FAIL {err}")
            total += 1
            continue
        ok, n, details = outcome
        total_ok += ok
        total += n
        status = "ok  " if ok == n else "FAIL"
        print(f"{status} {encoding}/{model_name}: {ok}/{n} folds reproduce the stored confusion matrix")
        for d in details:
            print(f"       {d}")

    print(f"\n{total_ok}/{total} fold predictions match; features: {len(names)} columns")
    return 0 if total_ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
