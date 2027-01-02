PY ?= python
TW ?= tunewright

.PHONY: data pipeline etl profile train evaluate serve lint test

data:      ## rebuild the made-up raw export
	$(PY) scripts/make_sample_data.py

etl:
	$(TW) etl
profile:
	$(TW) profile
train:
	$(TW) train
evaluate:
	$(TW) evaluate

pipeline: etl profile train evaluate  ## raw export to a gated model

serve:
	TUNEWRIGHT_OPEN=1 WEB_CONCURRENCY=2 gunicorn --bind 127.0.0.1:8000 'tunewright.serve:app_from_env()'

lint:
	ruff check . && ruff format --check . && mypy

test:
	pytest -q
