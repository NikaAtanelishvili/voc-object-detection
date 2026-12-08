# Developer entry points. Every target is listed in CLAUDE.md; stubs name the task that implements them.
.PHONY: setup fmt fmt-check lint test check kaggle-run kaggle-pull results report bench serve \
	docker-build docker-run deploy

UV := uv run

# Load KAGGLE_USERNAME etc. from the local, gitignored .env when it exists (CI has none).
-include .env
export

setup:
	uv sync
	$(UV) pre-commit install

fmt:
	$(UV) ruff format .

fmt-check:
	$(UV) ruff format --check .

lint:
	$(UV) ruff check .

test:
	$(UV) pytest -q

check: fmt-check lint test

# RUN is a config path for kaggle-run (e.g. configs/kaggle/env_check.yaml) and a run_id for kaggle-pull.
kaggle-run:
	$(UV) python scripts/kaggle_run.py --config $(RUN)

kaggle-pull:
	$(UV) python scripts/kaggle_pull.py $(RUN)

# Copy finished runs' small artifacts into results/ and rebuild results/experiments.csv.
results:
	$(UV) python scripts/collect_results.py

# Stubs below fail loudly so a missing target is never mistaken for a successful one.

# Regenerate generated tables inside reports/*.md from results/ (P3.6 experiments table; P5.1 the rest).
report:
	$(UV) python scripts/build_report_tables.py

bench:
	@echo "not implemented yet (P6.3)"; exit 1

# API at http://localhost:7860/docs, demo at /ui. Needs runs/<run_id>/weights/best.pt (configs/deploy.yaml).
serve:
	$(UV) uvicorn app.main:app --host 0.0.0.0 --port 7860

# HF_TOKEN from .env reaches the build only as a BuildKit secret (needed while the model repo is
# private; never written to a layer). An empty token is ignored by app/download_weights.py.
docker-build:
	set -a; [ -f .env ] && . ./.env; set +a; \
	HF_TOKEN="$${HF_TOKEN:-}" docker build -f app/Dockerfile --secret id=hf_token,env=HF_TOKEN \
		--build-arg GIT_SHA=$$(git rev-parse --short HEAD) -t vocdet-demo .

docker-run:
	docker run --rm -p 7860:7860 vocdet-demo

deploy:
	@echo "not implemented yet (P7.7)"; exit 1
