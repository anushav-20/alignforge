.PHONY: install lint test coverage quick pipeline check

install:
	pip install -e ".[all]"

lint:
	ruff check .

test:
	pytest

coverage:
	pytest --cov=alignforge --cov-report=term-missing

quick:
	python scripts/run_pipeline.py --quick

pipeline:
	python scripts/run_pipeline.py

check: lint test
