# semdefect: local developer targets. CPU-only, no network, nothing here submits a Slurm job.
# Run `make help` for the list.

PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest
CSV    ?= data/carinthia.csv
SEED   ?= 42
SPLITS ?= data/splits_seed$(SEED).json
MIDPOINT_MD  ?= docs/midpoint_report_template.md
MIDPOINT_PDF ?= results/midpoint_report.pdf

.DEFAULT_GOAL := help
.PHONY: help test test-fast lint splits verify-data midpoint-pdf

help: ## Show this help
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-zA-Z_-]+):.*## (.*)/  \1\t\2/' | sort
	@echo ""
	@echo "Variables: PYTHON=$(PYTHON) CSV=$(CSV) SEED=$(SEED) SPLITS=$(SPLITS)"
	@echo "           MIDPOINT_MD=$(MIDPOINT_MD) MIDPOINT_PDF=$(MIDPOINT_PDF)"

test: ## Run the full CPU pytest suite
	$(PYTEST) -q

test-fast: ## Run the suite without tests marked slow
	$(PYTEST) -q -m "not slow"

lint: ## Run pyflakes on src and tests if it is installed
	@if $(PYTHON) -c "import pyflakes" 2>/dev/null; then \
		$(PYTHON) -m pyflakes src tests; \
	else \
		echo "pyflakes is not installed; skipping lint (pip install pyflakes)"; \
	fi

splits: ## Write leakage-safe splits from CSV (needs workstream 1's semdefect.data.splits CLI)
	@if [ ! -f "$(CSV)" ]; then \
		echo "ERROR: $(CSV) not found. Download Carinthia (Zenodo 10715190) and unzip data.zip into data/ first."; exit 1; fi
	@if ! $(PYTHON) -c "import semdefect.data.splits" 2>/dev/null; then \
		echo "ERROR: semdefect.data.splits is not available yet (workstream 1). Install with 'pip install -e .' or wait for the module."; exit 1; fi
	$(PYTHON) -m semdefect.data.splits --csv $(CSV) --seed $(SEED) --out $(SPLITS)

verify-data: ## Run scripts/verify_dataset.py on the downloaded Carinthia data (workstream 1 script)
	@if [ ! -f scripts/verify_dataset.py ]; then \
		echo "scripts/verify_dataset.py does not exist yet (workstream 1 owns it). Nothing to run."; exit 1; fi
	@if [ ! -f "$(CSV)" ]; then \
		echo "ERROR: $(CSV) not found. Download Carinthia (Zenodo 10715190) and unzip data.zip into data/ first."; exit 1; fi
	$(PYTHON) scripts/verify_dataset.py --csv $(CSV)

midpoint-pdf: ## Render the midpoint checkpoint Markdown to a 2-page PDF (fails if longer)
	$(PYTHON) scripts/make_midpoint_pdf.py --input $(MIDPOINT_MD) --output $(MIDPOINT_PDF)
