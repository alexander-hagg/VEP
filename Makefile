# Convenience targets for reproducing the study.
# Requires the `vep` conda environment (see README.md).

PY ?= python

.PHONY: help check data test assets paper deposit clean

help:
	@echo "make data      verify the shipped data against the paper's numbers (~2 min)"
	@echo "make test      run the unit tests"
	@echo "make check     data + test"
	@echo "make assets    regenerate every paper figure and table from results/"
	@echo "make paper     compile paper/paper.pdf"
	@echo "make deposit   rebuild the dataset deposit described in Data Availability"

data:
	$(PY) scripts/verify_data.py --features

test:
	$(PY) -m pytest

check: data test

assets:
	PYTHON=$(PY) bash scripts/make_paper_assets.sh

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode paper.tex

deposit:
	$(PY) scripts/export_dataset_deposit.py

clean:
	cd paper && latexmk -C
