ifeq ($(OS),Windows_NT)
	PYTHON := .venv/Scripts/python.exe
	CLEAN_CMD = if exist artifacts rmdir /s /q artifacts
else
	PYTHON := .venv/bin/python
	CLEAN_CMD = rm -rf artifacts .pytest_cache __pycache__ src/__pycache__ tests/__pycache__
endif

PYTEST := $(PYTHON) -m pytest
VENV_STAMP := .venv/.installed

.PHONY: help venv install test run benchmark clean docker-build docker-run

help:
	@echo "Targets:"
	@echo "  venv         Create local Python virtual environment"
	@echo "  install      Install strictly pinned dependencies from requirements.txt"
	@echo "  test         Run full pytest suite (math, invariants, calibration)"
	@echo "  run          One-command setup + test + end-to-end valuation pipeline"
	@echo "  benchmark    Run high-throughput 25,000-bond inference benchmark"
	@echo "  clean        Remove generated artifacts and caches"
	@echo "  docker-build Build production Docker container"
	@echo "  docker-run   Run containerized valuation pipeline"

ifeq ($(OS),Windows_NT)
$(VENV_STAMP): requirements.txt
	@if not exist ".venv\Scripts\python.exe" (where uv >nul 2>nul && (uv venv --python 3.11 .venv) || (python -m venv .venv))
	@where uv >nul 2>nul && (uv pip install --python $(PYTHON) -r requirements.txt) || ($(PYTHON) -m pip install -r requirements.txt)
	@type nul > $(VENV_STAMP)

venv:
	@where uv >nul 2>nul && (uv venv --python 3.11 .venv) || (python -m venv .venv)
else
$(VENV_STAMP): requirements.txt
	@test -x $(PYTHON) || (if command -v uv >/dev/null 2>&1; then uv venv --python 3.11 .venv; else python3 -m venv .venv; fi)
	@if command -v uv >/dev/null 2>&1; then uv pip install --python $(PYTHON) -r requirements.txt; else $(PYTHON) -m pip install --upgrade pip && $(PYTHON) -m pip install -r requirements.txt; fi
	@touch $(VENV_STAMP)

venv:
	@if command -v uv >/dev/null 2>&1; then uv venv --python 3.11 .venv; else python3 -m venv .venv; fi
endif

install: $(VENV_STAMP)

test: $(VENV_STAMP)
	$(PYTEST) -v tests/

run: $(VENV_STAMP)
	$(PYTEST) -q tests/
	$(PYTHON) -m src.main --n-samples 6000 --seed 42 --output-dir artifacts --benchmark-n 25000 --save-model

benchmark: $(VENV_STAMP)
	$(PYTHON) -m src.main --n-samples 6000 --seed 42 --benchmark-n 25000 --output-dir artifacts

clean:
	$(CLEAN_CMD)

docker-build:
	docker build -t yubi-illiquid-valuation:latest .

docker-run:
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" yubi-illiquid-valuation:latest
