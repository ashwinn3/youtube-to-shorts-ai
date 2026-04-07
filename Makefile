PYTHON ?= python3
VENV ?= venv
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/python -m pytest
RUFF := $(VENV)/bin/python -m ruff
UVICORN := $(VENV)/bin/uvicorn

.PHONY: install install-ui backend ui test lint format db-stats

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -r requirements-dev.txt

install-ui:
	cd ui && npm install

backend:
	$(UVICORN) server.app:app --reload --port 8000

ui:
	cd ui && npm run dev

test:
	$(PYTEST)

lint:
	$(RUFF) check .
	npm --prefix ui run lint

format:
	$(RUFF) format .
	npm --prefix ui run format

db-stats:
	$(VENV)/bin/python scripts/runs_db.py stats
