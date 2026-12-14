# Flotsam developer workflow. `make` prints the target list.
#
# The same checks run in CI (.github/workflows/ci.yml); `make ci` reproduces
# that workflow locally end-to-end. Override the interpreter with e.g.
#   make test PYTHON=.venv/bin/python
PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

BLACK_DIRS := flotsam_pipeline flotsam_watershed web_demo web_console scripts tests
SAMPLE := simulation_output/sample_currents.nc
PYTEST := FLOTSAM_ECCO_NC=$(SAMPLE) $(PYTHON) -m pytest -q -m "not opencl"

.DEFAULT_GOAL := help
.PHONY: help install install-dev hooks sample lint format docs-check test         test-serial test-verify ci figures demo clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install the package (runtime dependencies only)
	$(PIP) install -e .

install-dev: ## Install dev tooling, then wire the git hooks
	$(PIP) install -e ".[web,test,dev]" httpx fonttools pypdf
	$(PYTHON) -m pre_commit install

hooks: ## Wire the pre-commit hooks (after install-dev)
	$(PYTHON) -m pre_commit install

sample: ## Generate the deterministic synthetic sample current field
	$(PYTHON) -m flotsam_pipeline.sample_data

lint: ## CI lint gate: black + docs consistency + bundled-font coverage
	$(PYTHON) -m black --check $(BLACK_DIRS)
	$(PYTHON) scripts/check_docs.py
	$(PYTHON) flotsam_pipeline/font_subset.py --check

format: ## Auto-format Python sources with the pinned black
	$(PYTHON) -m black $(BLACK_DIRS)

docs-check: ## Docs links/anchors/bilingual pairs + font coverage only
	$(PYTHON) scripts/check_docs.py
	$(PYTHON) flotsam_pipeline/font_subset.py --check

test: sample ## Portable suite (parallel; requires the [test] extras)
	$(PYTEST) -n auto --dist loadfile

test-serial: sample ## Portable suite in one process (for debugging failures)
	$(PYTEST)

test-verify: sample ## Parcels/OpenDrift oracle cross-validation ([verify] extras)
	$(PYTEST) tests/test_forcing_stokes_wind_fallback.py \
	  tests/test_oracle_masked_crossval.py tests/test_kernel_parcels_glorys.py \
	  tests/test_opendrift_crossval.py tests/test_opendrift_masked_crossval.py

ci: ## Reproduce the GitHub Actions workflow locally (scripts/ci_local.sh)
	bash scripts/ci_local.sh

figures: ## Regenerate README/VALIDATION figures from committed reports
	$(PYTHON) scripts/make_figures.py

demo: ## One-command offline demo (Docker; no network, no GPU)
	docker compose up --build

clean: ## Remove local caches and build artefacts
	rm -rf .pytest_cache build dist
	find flotsam_pipeline flotsam_watershed web_demo web_console scripts tests \
	  -name __pycache__ -type d -prune -exec rm -rf {} +
