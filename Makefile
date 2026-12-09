# Developer entry points (make <target>). Stubs name the task that implements them.
.PHONY: setup fmt fmt-check lint test check kaggle-run kaggle-pull results report bench serve \
	docker-build docker-build-pytorch docker-run docker-run-pytorch deploy onnx web web-local web-parity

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

# Local REST API images (ADR-016). docker-build: ONNX Runtime only (default, no PyTorch);
# docker-build-pytorch: the PyTorch backend. HF_TOKEN from .env reaches the build only as a BuildKit
# secret, for a private model repo (the current one is public); an empty token is ignored.
DOCKER_BUILD = set -a; [ -f .env ] && . ./.env; set +a; \
	HF_TOKEN="$${HF_TOKEN:-}" docker build -f app/Dockerfile --secret id=hf_token,env=HF_TOKEN \
		--build-arg GIT_SHA=$$(git rev-parse --short HEAD)

docker-build:
	$(DOCKER_BUILD) --target onnx -t vocdet-demo .

docker-build-pytorch:
	$(DOCKER_BUILD) --target pytorch -t vocdet-demo:pytorch .

docker-run:
	docker run --rm -p 7860:7860 vocdet-demo

docker-run-pytorch:
	docker run --rm -p 7860:7860 vocdet-demo:pytorch

# Static in-browser demo (ADR-017). onnx: export FP32/FP16/INT8 and measure them on val.
# web: build dist/space; web-local serves it with the local model at http://localhost:8000.
onnx:
	$(UV) python scripts/export_onnx.py

web:
	$(UV) python scripts/build_web.py

web-local:
	$(UV) python scripts/build_web.py --model-url model.onnx --out dist/local
	cp runs/$$($(UV) python -c "import yaml; print(yaml.safe_load(open('configs/deploy.yaml'))['run_id'])")/weights/best.onnx dist/local/model.onnx
	cd dist/local && python3 -m http.server 8000

web-parity:
	$(UV) python scripts/web_parity.py

# Publish the static demo to the Hugging Face Space (needs HF_TOKEN; the Space must exist, SDK static).
deploy:
	$(UV) python scripts/deploy_space.py
