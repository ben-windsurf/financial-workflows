
.PHONY: install dev clean test

install:
	pip install -e .

dev:
	pip install -r requirements.txt

test:
	pytest -q

clean:
	rm -rf build dist *.egg-info .pytest_cache
