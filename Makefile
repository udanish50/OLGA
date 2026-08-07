install:
	python -m pip install -e '.[dev]'

test:
	ruff check .
	pytest
	python scripts/validate_release.py
