# Solhelm — Read-only reproducibility & test targets
PYTHON ?= .venv/Scripts/python.exe

.PHONY: reproduce test

reproduce:
	$(PYTHON) scripts/reproduce.py

test:
	$(PYTHON) -m pytest -v
