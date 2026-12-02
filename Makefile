# Convenience targets for reproducing the study.
# Requires the `vep` conda environment (see README.md).

PY ?= python

.PHONY: help check data features test assets deposit

help:
	@echo "make data      verify the shipped data against the manuscript numbers (~2 min)"
	@echo "make features  check the feature definitions against the recorded manifest (~40 s)"
	@echo "make test      run the unit tests (~30 s)"
	@echo "make check     data + test"
	@echo "make assets    regenerate every manuscript figure and table into paper/"
	@echo "make deposit   rebuild the dataset deposit described in Data Availability"

data:
	$(PY) scripts/verify_data.py --features

features:
	$(PY) scripts/feature_manifest.py --check

test:
	$(PY) -m pytest

check: data features test

assets:
	PYTHON=$(PY) bash scripts/make_paper_assets.sh

deposit:
	$(PY) scripts/export_dataset_deposit.py
