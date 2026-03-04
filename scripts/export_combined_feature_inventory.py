"""Export exact CombinedFeatureEncoder feature inventory for publication.

This script uses runtime output from CombinedFeatureEncoder as source of truth,
then writes publication-ready supplementary artifacts:

- combined_feature_inventory.csv
- combined_feature_inventory.tsv
- combined_feature_inventory.md

The inventory preserves exact model-facing feature names and ordering while also
providing cleaned display labels and feature-group annotations.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vep.features.noah_original import CombinedFeatureEncoder


CANONICAL_RENAME_MAP: dict[str, str] = {
    "Species": "species",
    "ENaC subunit": "protein_subunit",
    "AA position": "mutation_position",
    "Initial AA": "wildtype_aa",
    "New AA": "variant_aa",
    "Effect": "effect",
    "Measuring Technique": "measuring_technique",
}


def _ensure_path(value: str) -> Path:
    """Validate and convert a CLI path argument.

    Parameters
    ----------
    value : str
        Path value from CLI.

    Returns
    -------
    Path
        Path object.
    """
    if not isinstance(value, str):
        raise TypeError(f"value is {type(value)}, but expected str")
    return Path(value)


def detect_delimiter(csv_path: Path) -> str:
    """Detect CSV delimiter using csv.Sniffer with safe fallback.

    Parameters
    ----------
    csv_path : Path
        Path to CSV file.

    Returns
    -------
    str
        Detected delimiter, defaulting to ';' when uncertain.
    """
    if not isinstance(csv_path, Path):
        raise TypeError(f"csv_path is {type(csv_path)}, but expected Path")

    sample: str = csv_path.read_text(encoding="utf-8", errors="ignore")[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return dialect.delimiter
    except csv.Error:
        return ";"


def load_mutation_dataframe(input_csv: Path, sep: str | None = None) -> pd.DataFrame:
    """Load and normalize mutation input data for feature extraction.

    Parameters
    ----------
    input_csv : Path
        Input dataset path.
    sep : str | None
        Explicit delimiter. If None, delimiter is auto-detected.

    Returns
    -------
    pd.DataFrame
        Normalized DataFrame with required columns for CombinedFeatureEncoder.
    """
    if not isinstance(input_csv, Path):
        raise TypeError(f"input_csv is {type(input_csv)}, but expected Path")
    if sep is not None and not isinstance(sep, str):
        raise TypeError(f"sep is {type(sep)}, but expected str or None")

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    delimiter: str = sep if sep is not None else detect_delimiter(input_csv)
    df: pd.DataFrame = pd.read_csv(input_csv, sep=delimiter)

    renamed_df: pd.DataFrame = df.rename(columns=CANONICAL_RENAME_MAP).copy()

    required_cols: list[str] = [
        "species",
        "protein_subunit",
        "mutation_position",
        "wildtype_aa",
    ]
    if "mutant_aa" not in renamed_df.columns and "variant_aa" not in renamed_df.columns:
        raise ValueError("Missing required column: 'mutant_aa' or 'variant_aa'")
    missing: list[str] = [col for col in required_cols if col not in renamed_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "variant_aa" not in renamed_df.columns and "mutant_aa" in renamed_df.columns:
        renamed_df["variant_aa"] = renamed_df["mutant_aa"]

    for lower_col in ["species", "protein_subunit", "wildtype_aa", "variant_aa"]:
        if lower_col in renamed_df.columns:
            renamed_df[lower_col] = renamed_df[lower_col].astype(str).str.strip().str.lower()
    renamed_df["wildtype_aa"] = renamed_df["wildtype_aa"].str.upper()
    renamed_df["variant_aa"] = renamed_df["variant_aa"].str.upper()

    if "mutation_position" in renamed_df.columns:
        renamed_df["mutation_position"] = pd.to_numeric(
            renamed_df["mutation_position"],
            errors="coerce",
        )
        renamed_df = renamed_df.dropna(subset=["mutation_position"]).copy()
        renamed_df["mutation_position"] = renamed_df["mutation_position"].astype(int)

    return renamed_df


def _infer_source(exact_name: str) -> str:
    """Infer source encoder from prefixed feature name."""
    if not isinstance(exact_name, str):
        raise TypeError(f"exact_name is {type(exact_name)}, but expected str")

    if exact_name.startswith("eng_"):
        return "engineered"
    if exact_name.startswith("noah_"):
        return "noah_original"
    return "unknown"


def _infer_group(exact_name: str) -> str:
    """Infer high-level feature group from exact feature name."""
    if not isinstance(exact_name, str):
        raise TypeError(f"exact_name is {type(exact_name)}, but expected str")

    source: str = _infer_source(exact_name)
    raw: str = exact_name.split("_", 1)[1] if "_" in exact_name else exact_name

    if source == "engineered":
        if raw.startswith("wt_"):
            return "aa_properties_wildtype"
        if raw.startswith("mt_"):
            return "aa_properties_variant"
        if raw.startswith("diff_"):
            return "aa_property_changes"
        if raw.startswith("blosum"):
            return "evolutionary"
        if raw in {"rsa", "bfactor", "dssp_helix", "dssp_sheet", "dssp_coil"}:
            return "structural"
        if raw.startswith("position"):
            return "positional"
        if raw.startswith("subunit_"):
            return "subunit_encoding"
        if raw.startswith("species_"):
            return "species_encoding"

    if source == "noah_original":
        if raw.startswith("wildtype_aa_"):
            return "aa_properties_wildtype"
        if raw.startswith("variant_aa_"):
            return "aa_properties_variant"
        if raw.startswith("aa_") and raw.endswith("_change"):
            return "aa_property_changes"
        if raw.startswith("blosum"):
            return "evolutionary"
        if raw in {"rsa", "cbeta_density", "b_factor", "ss_dssp", "is_unmappable"}:
            return "structural"
        if raw.startswith("aligned_position"):
            return "positional"

    return "other"


def _clean_display_label(exact_name: str) -> str:
    """Convert exact feature name to publication-friendly display label."""
    if not isinstance(exact_name, str):
        raise TypeError(f"exact_name is {type(exact_name)}, but expected str")

    source: str = _infer_source(exact_name)
    raw: str = exact_name.split("_", 1)[1] if "_" in exact_name else exact_name
    label: str = raw.replace("_", " ").replace("aa", "AA")

    label = label.replace("blosum", "BLOSUM")
    label = label.replace("rsa", "RSA")
    label = label.replace("dssp", "DSSP")

    prefix: str = "Engineered" if source == "engineered" else "Noah"
    return f"{prefix}: {label}"


def _high_level_class(feature_group: str) -> str:
    """Map detailed feature groups to publication-level feature classes.

    Parameters
    ----------
    feature_group : str
        Fine-grained feature group label.

    Returns
    -------
    str
        One of: "physicochemical", "structural", "sequential/evolutionary".
    """
    if not isinstance(feature_group, str):
        raise TypeError(f"feature_group is {type(feature_group)}, but expected str")

    if feature_group in {
        "aa_properties_wildtype",
        "aa_properties_variant",
        "aa_property_changes",
    }:
        return "physicochemical"

    if feature_group == "structural":
        return "structural"

    return "sequential/evolutionary"


def build_feature_inventory(feature_names: list[str]) -> pd.DataFrame:
    """Build tabular feature inventory from ordered exact names.

    Parameters
    ----------
    feature_names : list[str]
        Ordered list from CombinedFeatureEncoder.get_feature_names_out().

    Returns
    -------
    pd.DataFrame
        Publication-ready feature inventory.
    """
    if not isinstance(feature_names, list):
        raise TypeError(f"feature_names is {type(feature_names)}, but expected list[str]")

    for name in feature_names:
        if not isinstance(name, str):
            raise TypeError(f"feature name is {type(name)}, but expected str")

    rows: list[dict[str, Any]] = []
    for idx, exact_name in enumerate(feature_names, start=1):
        source_encoder: str = _infer_source(exact_name)
        raw_name: str = exact_name.split("_", 1)[1] if "_" in exact_name else exact_name
        feature_group: str = _infer_group(exact_name)
        rows.append(
            {
                "feature_index": idx,
                "exact_name": exact_name,
                "clean_display_label": _clean_display_label(exact_name),
                "source_encoder": source_encoder,
                "source_feature_name": raw_name,
                "feature_group": feature_group,
                "feature_class": _high_level_class(feature_group),
            }
        )

    return pd.DataFrame(rows)


def _definition_source_for_row(source_encoder: str, feature_group: str) -> str:
    """Map each feature row to a primary code-definition location."""
    if not isinstance(source_encoder, str):
        raise TypeError(f"source_encoder is {type(source_encoder)}, but expected str")
    if not isinstance(feature_group, str):
        raise TypeError(f"feature_group is {type(feature_group)}, but expected str")

    if source_encoder == "engineered":
        return "vep/features/engineered.py"

    if source_encoder == "noah_original":
        if feature_group in {"aa_properties_wildtype", "aa_properties_variant", "aa_property_changes"}:
            return "vep/features/noah_features/aa_features.py"
        if feature_group == "evolutionary":
            return "vep/features/noah_features/sequence_features.py"
        if feature_group == "positional":
            return "vep/features/noah_features/position_features.py"
        if feature_group == "structural":
            return "vep/features/noah_features/structural_features.py"
        return "vep/features/noah_features/feature_extractor.py"

    return "vep/features/noah_original.py"


def add_definition_sources(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """Add source-file provenance column to feature inventory."""
    if not isinstance(inventory_df, pd.DataFrame):
        raise TypeError(f"inventory_df is {type(inventory_df)}, but expected pd.DataFrame")

    output_df: pd.DataFrame = inventory_df.copy()
    output_df["definition_source"] = output_df.apply(
        lambda row: _definition_source_for_row(
            source_encoder=str(row["source_encoder"]),
            feature_group=str(row["feature_group"]),
        ),
        axis=1,
    )
    return output_df


def _build_markdown_summary(
    inventory_df: pd.DataFrame,
    input_csv: Path,
    expected_count: int,
) -> str:
    """Create concise publication-oriented markdown summary."""
    if not isinstance(inventory_df, pd.DataFrame):
        raise TypeError(f"inventory_df is {type(inventory_df)}, but expected pd.DataFrame")
    if not isinstance(input_csv, Path):
        raise TypeError(f"input_csv is {type(input_csv)}, but expected Path")
    if not isinstance(expected_count, int):
        raise TypeError(f"expected_count is {type(expected_count)}, but expected int")

    n_total: int = len(inventory_df)
    n_engineered: int = int((inventory_df["source_encoder"] == "engineered").sum())
    n_noah: int = int((inventory_df["source_encoder"] == "noah_original").sum())
    counts_by_group: pd.Series = inventory_df.groupby("feature_group").size().sort_values(ascending=False)

    group_lines: list[str] = [f"- {group}: {int(count)}" for group, count in counts_by_group.items()]

    count_status: str = "PASS" if n_total == expected_count else "MISMATCH"
    mismatch_note: str = (
        "- After deduplication, 18 redundant eng_ features are dropped, "
        "yielding 50 deduplicated combined features (19 eng_ + 31 noah_)."
    )

    return "\n".join(
        [
            "# CombinedFeatureEncoder Feature Inventory",
            "",
            "## Runtime provenance",
            f"- Input dataset: `{input_csv}`",
            "- Source of truth: `CombinedFeatureEncoder.get_feature_names_out()`",
            f"- Expected combined feature count: {expected_count}",
            f"- Runtime combined feature count: {n_total} ({count_status})",
            f"- Engineered features: {n_engineered}",
            f"- Noah features: {n_noah}",
            "",
            "## Feature groups",
            *group_lines,
            "",
            "## Reproducibility and mismatch notes",
            mismatch_note,
            "- Exact model-facing feature names are retained in `exact_name` (with `eng_` / `noah_` prefixes).",
            "- Human-readable publication labels are provided in `clean_display_label`.",
        ]
    )


def export_inventory(
    input_csv: Path,
    output_dir: Path,
    sep: str | None,
    expected_count: int,
) -> tuple[pd.DataFrame, Path, Path, Path]:
    """Generate and export exact combined-feature inventory artifacts.

    Parameters
    ----------
    input_csv : Path
        Input mutation CSV file.
    output_dir : Path
        Output directory for publication artifacts.
    sep : str | None
        Delimiter override.
    expected_count : int
        Expected number of combined features.

    Returns
    -------
    tuple[pd.DataFrame, Path, Path, Path]
        Inventory DataFrame and output paths for CSV, TSV, and Markdown.
    """
    if not isinstance(input_csv, Path):
        raise TypeError(f"input_csv is {type(input_csv)}, but expected Path")
    if not isinstance(output_dir, Path):
        raise TypeError(f"output_dir is {type(output_dir)}, but expected Path")
    if sep is not None and not isinstance(sep, str):
        raise TypeError(f"sep is {type(sep)}, but expected str or None")
    if not isinstance(expected_count, int):
        raise TypeError(f"expected_count is {type(expected_count)}, but expected int")

    df: pd.DataFrame = load_mutation_dataframe(input_csv=input_csv, sep=sep)

    encoder_a = CombinedFeatureEncoder()
    encoder_b = CombinedFeatureEncoder()

    encoder_a.fit(df)
    feature_names_a: list[str] = list(encoder_a.get_feature_names_out())

    encoder_b.fit(df)
    feature_names_b: list[str] = list(encoder_b.get_feature_names_out())

    if feature_names_a != feature_names_b:
        raise RuntimeError("Feature-name ordering is not stable across repeated fits")

    inventory_df: pd.DataFrame = build_feature_inventory(feature_names_a)
    inventory_df = add_definition_sources(inventory_df)

    if len(inventory_df) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} features but got {len(inventory_df)}. "
            "Inspect encoder configuration or input schema."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path: Path = output_dir / "combined_feature_inventory.csv"
    tsv_path: Path = output_dir / "combined_feature_inventory.tsv"
    md_path: Path = output_dir / "combined_feature_inventory.md"

    inventory_df.to_csv(csv_path, index=False)
    inventory_df.to_csv(tsv_path, index=False, sep="\t")
    md_path.write_text(
        _build_markdown_summary(
            inventory_df=inventory_df,
            input_csv=input_csv,
            expected_count=expected_count,
        ),
        encoding="utf-8",
    )

    return inventory_df, csv_path, tsv_path, md_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Export exact CombinedFeatureEncoder feature inventory "
            "as CSV/TSV/Markdown for publication."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=_ensure_path,
        default=Path("noah_thesis_code/data/processed/mutant_data_cleaned.csv"),
        help="Input mutation CSV (default: noah_thesis_code/data/processed/mutant_data_cleaned.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=_ensure_path,
        default=Path("results/publication"),
        help="Directory to write combined feature inventory artifacts",
    )
    parser.add_argument(
        "--sep",
        type=str,
        default=None,
        help="Optional CSV delimiter override. If omitted, auto-detected.",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=50,
        help="Expected number of combined features (default: 50)",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args: argparse.Namespace = parse_args()
    inventory_df, csv_path, tsv_path, md_path = export_inventory(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        sep=args.sep,
        expected_count=args.expected_count,
    )

    print(f"Exported {len(inventory_df)} features")
    print(f"CSV: {csv_path}")
    print(f"TSV: {tsv_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
