.PHONY: install generate train test lint typecheck package check run

install:
	python -m pip install -e ".[dev]"

generate:
	fraudshield-generate --size 50000

train:
	fraudshield-train --rows 50000

test:
	pytest --cov=fraudshield --cov-report=term-missing --cov-fail-under=85

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy

package:
	python -m build

check: lint typecheck test package

run:
	uvicorn fraudshield.api:app --reload
