.PHONY: setup data inspect up down test lint

setup:            ## install deps + git hooks
	uv sync
	uv run pre-commit install

data:             ## download the benchmark release into data/raw (gitignored)
	uv run python scripts/download_benchmark.py

inspect:          ## per-source document counts and question-type counts
	uv run python scripts/inspect_corpus.py

up:               ## start Qdrant (:6333) and Phoenix (:6006)
	docker compose up -d

down:
	docker compose down

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .
