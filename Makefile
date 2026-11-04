# semdefect: local developer targets. CPU-only, no network, nothing here submits a Slurm job.
# Run `make help` for the list.
#
# Data root convention (docs/CONVENTIONS.md, src/semdefect/common/paths.py): DATA_ROOT is the directory that
# CONTAINS data/, i.e. $(DATA_ROOT)/data/carinthia.csv and $(DATA_ROOT)/data/images/. The real archive
# (Zenodo 10715190 data.zip) unzips into exactly that layout; the default real root is data_real/carinthia.

PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest
DATA_ROOT ?= data_real/carinthia
CSV    ?= $(DATA_ROOT)/data/carinthia.csv
SEED   ?= 42
SPLITS ?= splits/carinthia_seed$(SEED).json
VERIFY_OUT ?= results/verify_dataset/report.json
MIDPOINT_MD  ?= docs/midpoint_report_template.md
MIDPOINT_PDF ?= results/midpoint_report.pdf
export PYTHONPATH := src:$(PYTHONPATH)

.DEFAULT_GOAL := help
.PHONY: help test test-fast lint splits verify-data slurm-prep midpoint-pdf

help: ## Show this help
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-zA-Z_-]+):.*## (.*)/  \1\t\2/' | sort
	@echo ""
	@echo "Variables: PYTHON=$(PYTHON) DATA_ROOT=$(DATA_ROOT) CSV=$(CSV) SEED=$(SEED) SPLITS=$(SPLITS)"
	@echo "           VERIFY_OUT=$(VERIFY_OUT) MIDPOINT_MD=$(MIDPOINT_MD) MIDPOINT_PDF=$(MIDPOINT_PDF)"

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

verify-data: ## Measure the downloaded data (sizes, counts, border widths, near-duplicates) into VERIFY_OUT
	@if [ ! -f "$(CSV)" ]; then \
		echo "ERROR: $(CSV) not found. Unzip Zenodo 10715190 data.zip so that $(DATA_ROOT)/data/carinthia.csv exists."; exit 1; fi
	@mkdir -p $(dir $(VERIFY_OUT))
	$(PYTHON) scripts/verify_dataset.py --root $(DATA_ROOT) --out $(VERIFY_OUT)

splits: ## Write leakage-safe splits to the tracked SPLITS path, honouring near-duplicate groups from VERIFY_OUT
	@if [ ! -f "$(CSV)" ]; then \
		echo "ERROR: $(CSV) not found. Unzip Zenodo 10715190 data.zip so that $(DATA_ROOT)/data/carinthia.csv exists."; exit 1; fi
	@if [ ! -f "$(VERIFY_OUT)" ]; then \
		echo "ERROR: $(VERIFY_OUT) not found. Run 'make verify-data' first so near-duplicate groups stay on one side."; exit 1; fi
	@mkdir -p $(dir $(SPLITS))
	$(PYTHON) -m semdefect.data.splits --csv $(CSV) --seed $(SEED) --near-dup-report $(VERIFY_OUT) --out $(SPLITS)

slurm-prep: ## Create logs/ (needed BEFORE sbatch: #SBATCH --output=logs/... is opened at submit time)
	@mkdir -p logs
	@echo "logs/ ready. Partitions in scripts/slurm/*.sbatch are UNVERIFIED placeholders; verify with sinfo and sacctmgr first."

midpoint-pdf: ## Render the midpoint checkpoint Markdown to a 2-page PDF (fails if longer)
	$(PYTHON) scripts/make_midpoint_pdf.py --input $(MIDPOINT_MD) --output $(MIDPOINT_PDF)
