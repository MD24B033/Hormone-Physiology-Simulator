# Hormone Physiology Analyser
#
# Windows note: these targets call the venv interpreter directly, so they work
# from Git Bash / make on Windows as well as from a POSIX shell.

PY ?= .venv/Scripts/python.exe
ifeq ($(wildcard $(PY)),)
PY := .venv/bin/python
endif

.PHONY: help venv install run test lint format check all clean

help:
	@echo "venv     - create the Python 3.12 virtual environment"
	@echo "install  - install runtime + dev dependencies into the venv"
	@echo "run      - launch the Streamlit app"
	@echo "test     - run the test suite"
	@echo "lint     - ruff check + black --check"
	@echo "format   - black + ruff --fix"
	@echo "check    - lint then test"
	@echo "clean    - remove caches and build artefacts"

venv:
	py -3.12 -m venv .venv || python3 -m venv .venv
	$(PY) -m pip install --upgrade pip

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

run:
	$(PY) -m streamlit run app/Home.py

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests app
	$(PY) -m black --check src tests app

format:
	$(PY) -m black src tests app
	$(PY) -m ruff check --fix src tests app

check: lint test

all: install check

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
