.PHONY: install generate train test lint run

install:
	python -m pip install -e ".[dev]"

generate:
	fraudshield-generate --size 50000

train:
	fraudshield-train --rows 50000

test:
	pytest

lint:
	ruff check .
	ruff format --check .

run:
	uvicorn fraudshield.api:app --reload

