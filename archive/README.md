# Archived Code

This directory contains archived code from earlier development phases:

## noah_thesis_code/
Noah Plingen's Master thesis code (2024). Contains the original domain-driven
approach using engineered features from AAIndex, structural data (PDB 6BQN),
and BLOSUM62 matrices.

This code has been refactored into the main `vep/` package:
- Features → `vep/features/engineered.py`
- Models → `vep/models/`
- Training → `vep/training/`

## src/
Original postdoc code with data-driven sequence encoding approach.
This code has been refactored into:
- Encoding → `vep/data/encoders.py`
- Models → `vep/models/`

## experiments/
Original experiment scripts from postdoc's work. 
Replaced by unified `vep/training/runner.py` and `scripts/run_comparison.py`.

## notebooks/
Original Jupyter notebooks. May be updated to use new `vep/` package.
