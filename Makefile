.PHONY: setup data inspect up down test lint index serve web load eval eval-retrieval evalset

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

index:            ## chunk + embed + load Qdrant for CONFIG (default: e0 baseline)
	uv run python scripts/build_index.py $(or $(CONFIG),configs/experiments/e0_baseline.yaml)

serve:            ## API on http://127.0.0.1:8000 (docs at /docs) for CONFIG (default: cited answers)
	ENTSEARCH_CONFIG=$(or $(CONFIG),configs/experiments/e6_cited.yaml) uv run uvicorn entsearch.api.main:app --port 8000

web:              ## UI on http://localhost:5173 (needs `make serve`)
	cd frontend && npm install && npm run dev

load:             ## load test against the running API (LOAD=configs/load/...)
	uv run python evals/load_test.py $(or $(LOAD),configs/load/dev_10users.yaml)

eval:             ## full scorecard (generation + judge) on dev for CONFIG; cached LLM calls
	uv run python evals/run_experiment.py $(or $(CONFIG),configs/experiments/e0_baseline.yaml) --split dev

eval-retrieval:   ## retrieval-only scorecard on dev for CONFIG (~1 min)
	uv run python evals/run_experiment.py $(or $(CONFIG),configs/experiments/e0_baseline.yaml) --split dev --retrieval-only

evalset:          ## dev/test split of the benchmark questions
	uv run python evals/build_eval_set.py configs/evalsets/v1.yaml
