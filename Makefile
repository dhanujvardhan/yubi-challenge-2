ifeq ($(OS),Windows_NT)
	PYTHON ?= .venv/Scripts/python.exe
	CLEAN_CMD = if exist artifacts rmdir /s /q artifacts
else
	PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
	CLEAN_CMD = rm -rf artifacts .pytest_cache __pycache__ src/__pycache__ tests/__pycache__
endif

PYTEST ?= $(PYTHON) -m pytest

.PHONY: help venv install test run benchmark clean docker-build docker-run

help:
	@echo "Targets:"
	@echo "  venv         Create local Python 3.11 virtual environment"
	@echo "  install      Install strictly pinned dependencies from requirements.txt"
	@echo "  test         Run full pytest suite (math, invariants, calibration)"
	@echo "  run          Execute end-to-end training, conformal calibration & reporting"
	@echo "  benchmark    Run high-throughput 25,000-bond inference benchmark"
	@echo "  clean        Remove generated artifacts and caches"
	@echo "  docker-build Build production Docker container"
	@echo "  docker-run   Run containerized valuation pipeline"

venv:
	uv venv --python 3.11 .venv

install:
	uv pip install --python $(PYTHON) -r requirements.txt

test:
	$(PYTEST) -v tests/

run:
	$(PYTHON) -m src.main --n-samples 6000 --seed 42 --output-dir artifacts --benchmark-n 25000 --save-model

benchmark:
	$(PYTHON) -m src.main --n-samples 6000 --seed 42 --benchmark-n 25000 --output-dir artifacts

clean:
	$(CLEAN_CMD)

docker-build:
	docker build -t yubi-illiquid-valuation:latest .

docker-run:
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" yubi-illiquid-valuation:latest
