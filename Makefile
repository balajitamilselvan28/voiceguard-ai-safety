.PHONY: install serve test lint smoke docker-runtime docker-test

PYTHON ?= py -3.12
UV = $(PYTHON) -m uv

install:
	$(UV) sync --frozen --group dev

serve:
	$(UV) run --frozen uvicorn voiceguard.main:app --reload

test:
	$(UV) run --frozen pytest -q

lint:
	$(UV) run --frozen ruff check .

smoke:
	$(UV) run --frozen python scripts/smoke_test.py

docker-runtime:
	docker build --target runtime -t voiceguard:runtime .

docker-test:
	docker build --target test -t voiceguard:test . && docker run --rm voiceguard:test
