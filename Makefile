# Convenience targets for reproducing the study.
# Requires the `vep` conda environment (see README.md).

PY ?= python

.PHONY: help check data test assets deposit

help:
	@echo "make data      verify the shipped data against the manuscript numbers (~2 min)"
	@echo "make test      run the unit tests (~30 s)"
	@echo "make check     data + test"
	@echo "make assets    regenerate every manuscript figure and table into paper/"
	@echo "make deposit   rebuild the dataset deposit described in Data Availability"

data:
	$(PY) scripts/verify_data.py --features

test:
	$(PY) -m pytest

check: data test

assets:
	PYTHON=$(PY) bash scripts/make_paper_assets.sh

deposit:
	$(PY) scripts/export_dataset_deposit.py
