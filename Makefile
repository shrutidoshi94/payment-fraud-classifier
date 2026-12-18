.PHONY: setup lint test check
setup:
	pip install -r requirements.txt
lint:
	ruff check src tests scripts
test:
	pytest -q
check: lint test
