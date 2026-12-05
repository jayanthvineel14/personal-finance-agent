PYTHON ?= python

.PHONY: install lint format typecheck security audit test smoke shellcheck hadolint check seed run \
	docker-build docker-up docker-down clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

typecheck:
	$(PYTHON) -m mypy

security:
	$(PYTHON) -m bandit -c pyproject.toml -r finance_agent

audit:
	$(PYTHON) -m pip_audit --skip-editable

test:
	$(PYTHON) -m pytest -q

smoke:
	PYTHON=$(PYTHON) bash scripts/smoke.sh

shellcheck:
	shellcheck scripts/*.sh

hadolint:
	hadolint Dockerfile

check: lint typecheck security test smoke shellcheck

seed:
	$(PYTHON) -m finance_agent.cli init-db
	$(PYTHON) -m finance_agent.cli seed-demo

run:
	$(PYTHON) -m finance_agent.cli serve

docker-build:
	docker build --tag personal-finance-agent:local .

docker-up:
	docker compose up --detach --build --wait

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
