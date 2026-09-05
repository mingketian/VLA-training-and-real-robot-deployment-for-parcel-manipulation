# ParcelVLA
#
#   make install    editable install with dev and viz extras
#   make test       the full suite (no robot, no GPU, ~1 s)
#   make lint       ruff
#   make results    regenerate results/tables/ from the recorded measurements
#   make figures    regenerate results/figures/ from the tables
#   make check      lint + test + assert the diagram still matches its tables
#   make all        install, check, regenerate everything

PYTHON ?= python

.PHONY: install test lint fmt results figures diagram check all clean

install:
	$(PYTHON) -m pip install -e ".[dev,viz]"

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tools tests

fmt:
	$(PYTHON) -m ruff check --fix src tools tests

results:
	$(PYTHON) tools/make_results.py

figures: results
	$(PYTHON) tools/make_figures.py
	$(PYTHON) tools/make_architecture.py

diagram:
	$(PYTHON) tools/make_architecture.py --check

check: lint test diagram

all: install check figures

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ src/*.egg-info
