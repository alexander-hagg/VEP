#!/usr/bin/env python
"""
Rebuild comparison_summary_all_datasets.csv from JSON experiment outputs.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, List

import pandas as pd


REQUIRED_KEYS: List[str] = [
    "model_name",
    "encoding",
    "dataset_name",
    "overall_mean_f1",
    "overall_std_f1",
    "n_features",
    "n_samples",
]


def _validate_path(path: Path) -> None:
    if not isinstance(path, Path):
        raise TypeError(f"path is {type(path)}, but expected pathlib.Path")


def _load_json(path: Path) -> dict:
    _validate_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Result file is not a JSON object: {path}")
    for key in REQUIRED_KEYS:
        if key not in data:
            raise ValueError(f"Missing required key '{key}' in {path}")
    return data


def _row_from_result(path: Path) -> dict:
    _validate_path(path)
    data = _load_json(path)
    timestamp = data.get("timestamp")
    if not isinstance(timestamp, str):
        timestamp = datetime.fromtimestamp(path.stat().st_mtime).isoformat()
    return {
        "model": data["model_name"],
        "encoding": data["encoding"],
        "dataset": data["dataset_name"],
        "mean_f1": data["overall_mean_f1"],
        "std_f1": data["overall_std_f1"],
        "n_features": data["n_features"],
        "n_samples": data["n_samples"],
        "timestamp": timestamp,
        "source_file": str(path),
    }


def rebuild_summary(results_dir: Path, output_path: Path) -> pd.DataFrame:
    """
    Build summary CSV by aggregating all JSON result files.

    Parameters
    ----------
    results_dir : Path
        Directory containing JSON result files.
    output_path : Path
        Destination CSV path.

    Returns
    -------
    pd.DataFrame
        Deduplicated summary rows.
    """
    _validate_path(results_dir)
    _validate_path(output_path)

    json_files = sorted(results_dir.glob("*.json"))
    if len(json_files) == 0:
        raise FileNotFoundError(f"No JSON files found under {results_dir}")

    rows = [_row_from_result(path) for path in json_files]
    df = pd.DataFrame(rows)

    df = df.sort_values(by=["model", "encoding", "dataset", "timestamp"])
    df = df.drop_duplicates(subset=["model", "encoding", "dataset"], keep="last")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild comparison summary from JSON results")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/comparison",
        help="Directory containing JSON result files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/comparison/comparison_summary_all_datasets.csv",
        help="Output CSV path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    rebuild_summary(results_dir, output_path)
    print(f"✅ Rebuilt summary: {output_path}")


if __name__ == "__main__":
    main()
