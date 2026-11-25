.PHONY: install install-ml dev serve test lint format train eval vocab-experiment docker

install:
	python -m pip install -r requirements-dev.txt

install-ml:
	python -m pip install -r requirements-ml.txt

dev: serve

serve:
	python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

test:
	python -m pytest

lint:
	python -m ruff check backend scripts

format:
	python -m black backend scripts

# Example training runs (edit configs/ or override with --set key=value)
train:
	python -m backend.app.ml.train --config configs/indicbart_ss.yaml

eval:
	python -m backend.app.ml.evaluate --config configs/eval_indic.yaml

vocab-experiment:
	python -m backend.app.ml.vocab_experiment --config configs/indicbart_ss.yaml --variants tied,untied

docker:
	docker compose up --build
