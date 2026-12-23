# Tunewright

Tunewright turns a raw helpdesk export into a support ticket classifier you can call over HTTP. It routes each ticket to billing, account access, bug report, feature request or shipping, and flags the ones it is unsure about for a person to read.

The whole path is in one repository and runs on a laptop CPU in about a minute:

```
raw export (JSON lines)
   │  Spark: clean text, strip personal details, fix labels, drop duplicates, split by text hash
   ▼
Parquet (train / validation / test)
   │  pandas: class balance, leakage, leftover personal data, minimum examples per class
   ▼
LoRA fine-tune (PEFT): adapter weights + merged model, early stopping on validation macro-F1
   │
   ▼
evaluation gate on the test split (per-class report, confusion matrix, common mistakes)
   │
   ▼
Flask API (gunicorn, Docker): POST /v1/classify      ONNX export (checked against PyTorch)
```

> Portfolio project, built with AI-assisted engineering. The sample data is made up (see below).

**[Try the model in your browser](https://csjony.github.io/tunewright/)**: CI runs the whole pipeline on every push, exports the model to ONNX and publishes it with [ONNX Runtime Web](https://onnxruntime.ai/), so you can type a ticket and see where it goes, with each category's score and the words that decided it. The page checks on load that the browser model answers exactly like the Docker container did, and lets you explore the test results: per-category precision and recall, a confusion matrix you can click to read the misrouted tickets, and a slider for the review threshold that shows how many tickets get routed automatically and how many of those go to the wrong team.

| Try a ticket | Pick the review threshold |
|---|---|
| [![A ticket classified in the browser, with scores and the words that decided it](https://csjony.github.io/tunewright/shots/try.png)](https://csjony.github.io/tunewright/) | [![Coverage and accuracy by threshold on the test split](https://csjony.github.io/tunewright/shots/threshold.png)](https://csjony.github.io/tunewright/#threshold) |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"

make pipeline        # etl, profile, train, evaluate
tunewright export    # ONNX model, vocabulary and settings in artifacts/onnx (pip install -e ".[export]")
make serve           # gunicorn on 127.0.0.1:8000
```

```bash
curl -s localhost:8000/v1/classify -H 'content-type: application/json' \
  -d '{"subject": "Where is my order", "body": "Order #12345 has not arrived yet"}'
```

```jsonc
// example response
{"results": [{"category": "shipping", "confidence": 0.97, "needs_review": false,
              "scores": {"account_access": 0.01, "billing": 0.01, "bug_report": 0.0, "feature_request": 0.01, "shipping": 0.97}}]}
```

Send up to 32 tickets at once as `{"tickets": [{"subject": "...", "body": "..."}, ...]}`. Spark needs Java 17 or 21 on the path.

## What each step does

**Spark ETL** (`tunewright etl`, [src/tunewright/etl.py](src/tunewright/etl.py)). Reads the export with an explicit schema, joins subject and body, lower-cases, strips HTML, and replaces e-mail addresses, phone numbers and links with placeholders. Messy labels (`BILLING `, `Bug`, `idea`, `delivery`) map to the five categories; rows with no usable label or too little text are dropped. When the same text was sent twice, the first ticket is kept. The split is a hash of the cleaned text, so a text can never be in both train and test, and the split does not change when rows arrive in a different order. Counts of every dropped row go to `etl_stats.json`.

**One set of cleaning rules.** The regular expressions live once in [text.py](src/tunewright/text.py). Spark applies them with `regexp_replace`, the API applies them with Python `re`, and a test feeds tricky strings through both and checks the output is identical, so the text the model sees at serving time is cleaned exactly like its training data.

**pandas data checks** (`tunewright profile`). Class counts per split, text lengths, the imbalance ratio, texts that appear in more than one split, personal data left after cleaning, duplicates, and any class missing from a split. Training refuses to start while a check fails.

**LoRA fine-tuning** (`tunewright train`). Uses [PEFT](https://github.com/huggingface/peft) to train low-rank adapters on the attention projections plus the classification head, with class-weighted loss, gradient clipping, a one-cycle learning rate and early stopping on validation macro-F1. Runs are reproducible: seeds are fixed and deterministic algorithms are on. Output:

- `artifacts/adapter/` the adapter alone (a few MB for DistilBERT, against about 250 MB for the full model), to version and ship on top of a shared base;
- `artifacts/model/` the adapter merged into the base, plus the tokenizer, which is what serving loads, so inference needs no PEFT;
- `artifacts/train_metrics.json` per-epoch loss and validation scores, trainable vs total parameters.

`--base tiny` (the default) builds a small BERT-style model and a word-level tokenizer from the training texts, fully offline, so tests and CI need no downloads. For a real run, pass a Hugging Face model id; target modules are known for BERT, RoBERTa, DistilBERT and DeBERTa-v2:

```bash
tunewright train --base distilbert-base-uncased --learning-rate 2e-4 --epochs 4 --max-length 128
```

**Evaluation gate** (`tunewright evaluate`). Scores the held-out test split and writes `reports/eval.json` and `reports/eval.md` with macro-F1, per-class precision and recall, the confusion matrix, and the most common mistakes with an example each. It exits non-zero under `--min-macro-f1` (default 0.85), so CI blocks a model that got worse.

**Serving** ([serve.py](src/tunewright/serve.py)). Flask app factory behind gunicorn. Validates input (object shape, string fields, batch size, length), checks an optional `x-api-key` in constant time, logs each request with its latency, and marks predictions under `TUNEWRIGHT_REVIEW_BELOW` (default 0.6) with `needs_review: true` so they can go to a person instead of being routed automatically. `GET /healthz` lists the labels the loaded model knows.

**ONNX export** (`tunewright export`, [export.py](src/tunewright/export.py)). Exports the merged model to ONNX (any batch size and length), runs ONNX Runtime and PyTorch side by side on real test texts and refuses to write the files if their logits differ by more than 1e-4, then saves the vocabulary in id order and a `model.json` with the labels, special token ids, maximum length and review threshold. That is everything a runtime without PyTorch needs: the demo page tokenizes in JavaScript and runs the model with ONNX Runtime Web, and the published page checks on load that it answers like the API container.

## The sample data

`data/raw/tickets.jsonl` holds 2,460 made-up tickets from [scripts/make_sample_data.py](scripts/make_sample_data.py). It is built to have the problems a real export has: HTML, e-mail addresses and phone numbers in the text, upper-case shouting, empty tickets, unknown and inconsistently written labels, and tickets sent twice. On it the pipeline drops 58 rows with no usable label, 48 with too little text and 131 duplicates, keeping 2,223 (1,767 train, 225 validation, 231 test).

The tickets come from templates, so the classes are easy to tell apart and the tiny model reaches a test macro-F1 near 1.0 in about 25 seconds on a CPU. Real tickets are harder; expect lower scores and use a pre-trained base. The point of the sample is to exercise every step, not to claim a score.

## Docker

```bash
make pipeline
docker build -t tunewright .
docker run -p 8000:8000 -e TUNEWRIGHT_API_KEY=change-me tunewright
```

The image installs CPU-only PyTorch and copies only the merged model.

## Tests and CI

```bash
make lint   # ruff, ruff format, mypy --strict
make test   # 32 tests: cleaning rules, Spark ETL, data checks, training, evaluation gate, API
```

GitHub Actions runs lint, the tests (with Java for Spark), then the full pipeline on the sample export, builds the serving image and checks that it answers a real request and rejects one without the key. The data profile and evaluation report are posted to the run summary.

## Layout

```
src/tunewright/
  text.py       cleaning rules and label aliases shared by ETL and serving
  etl.py        Spark job
  profile.py    pandas data checks
  model.py      base model, tiny offline tokenizer, LoRA setup
  train.py      training loop
  predict.py    load a model directory and classify
  evaluate.py   test-set report and gate
  serve.py      Flask API
  export.py     ONNX export, checked against PyTorch
  cli.py        tunewright etl | profile | train | evaluate | export | serve
demo/           the demo page: build script, browser tokenizer and ONNX Runtime Web app
scripts/make_sample_data.py
tests/
```

## License

MIT
