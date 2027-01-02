<div align="center">

# Tunewright

**From a raw helpdesk export to a served ticket classifier: Spark ETL, data checks, LoRA fine-tuning, an evaluation gate, a Flask API and ONNX in the browser.**

<p><a href="https://csjony.github.io/tunewright/"><img alt="Try the model" src="https://img.shields.io/badge/Try%20the%20model-in%20your%20browser-1e293b?style=for-the-badge"></a></p>

<p><a href="https://github.com/csjony/tunewright/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/csjony/tunewright/actions/workflows/ci.yml/badge.svg"></a>
<a href="https://github.com/csjony/tunewright/actions/workflows/pages.yml"><img alt="Demo site build" src="https://github.com/csjony/tunewright/actions/workflows/pages.yml/badge.svg"></a><br>
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="Apache Spark" src="https://img.shields.io/badge/Apache%20Spark-E25A1C?style=flat-square&logo=apachespark&logoColor=white">
<img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
<img alt="LoRA (PEFT)" src="https://img.shields.io/badge/LoRA%20%28PEFT%29-FFD21E?style=flat-square">
<img alt="Flask" src="https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white">
<img alt="ONNX" src="https://img.shields.io/badge/ONNX-005CED?style=flat-square&logo=onnx&logoColor=white">
<img alt="license MIT" src="https://img.shields.io/badge/license%20MIT-64748b?style=flat-square"></p>

</div>

> Portfolio project, built with AI-assisted engineering. The sample data is made up.

![Tunewright walkthrough: a late parcel goes to shipping, a refund to billing, an unclear ticket to a person, then its score on 90 tickets it had never seen](docs/walkthrough.gif)

It routes each ticket to billing, account access, bug report, feature request or shipping, and flags the ones it is unsure about for a person to read. The whole path runs on a laptop CPU in a few minutes, and CI runs it on every push.

## For reviewers

**What it shows, in 30 seconds**

- Data engineering before modelling: Spark cleaning, personal data stripped, labels fixed, duplicates dropped and a leak-free split by text hash.
- Data quality checks in pandas that stop the run when the data is wrong.
- Parameter-efficient fine-tuning with LoRA, early stopping and a test-set gate on macro-F1.
- Serving: a Flask API with gunicorn and Docker, and an ONNX export checked against PyTorch.

**Code worth reading**

| File | Why |
| --- | --- |
| [`src/tunewright/etl.py`](src/tunewright/etl.py#L68) | The Spark transform: cleaning, de-duplication and the split |
| [`src/tunewright/profile.py`](src/tunewright/profile.py) | Data checks: balance, leakage and leftover personal data |
| [`src/tunewright/train.py`](src/tunewright/train.py) | LoRA fine-tuning with early stopping |
| [`src/tunewright/evaluate.py`](src/tunewright/evaluate.py) | The evaluation gate |
| [`src/tunewright/serve.py`](src/tunewright/serve.py) | The Flask API |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install --require-hashes --no-deps -r requirements-dev.lock && pip install --no-deps -e .

make pipeline        # etl, profile, train, evaluate
tunewright export    # ONNX model, vocabulary and settings in artifacts/onnx
make serve           # gunicorn on 127.0.0.1:8000
```

```bash
curl -s localhost:8000/v1/classify -H 'content-type: application/json' \
  -d '{"subject": "Where is my order", "body": "Order #12345 has not arrived yet"}'
```

```jsonc
// example response
{"results": [{"category": "shipping", "confidence": 0.97, "needs_review": false, "truncated": false,
              "scores": {"account_access": 0.01, "billing": 0.01, "bug_report": 0.0, "feature_request": 0.01, "shipping": 0.97}}]}
```

Send up to 32 tickets at once as `{"tickets": [{"subject": "...", "body": "..."}, ...]}`. Spark needs Java 17 or 21 on the path.

## What each step does

**Spark ETL** (`tunewright etl`, [src/tunewright/etl.py](src/tunewright/etl.py)). Reads the export with an explicit schema, joins subject and body, lower-cases, strips HTML, and replaces e-mail addresses, links and long numbers (phones, cards, accounts) with placeholders. Names stay: finding those takes a model of its own. Messy labels (`BILLING `, `Bug`, `idea`, `delivery`) map to the five categories; rows with no usable label or too little text are dropped. When the same text was sent twice, the first ticket is kept. The split is a hash of the cleaned text, so a text can never be in both train and test, and the split does not change when rows arrive in a different order. Counts of every dropped row go to `etl_stats.json`.

**One set of cleaning rules.** The regular expressions live once in [text.py](src/tunewright/text.py). Spark applies them with `regexp_replace`, the API applies them with Python `re`, the demo page applies them in JavaScript, and tests feed tricky strings (no-break spaces, entities, Turkish and Greek capitals) through all three and check the output is identical, so the text the model sees at serving time is cleaned exactly like its training data.

**pandas data checks** (`tunewright profile`). Class counts per split, text lengths, the imbalance ratio, texts that appear in more than one split, personal data left after cleaning, duplicates, and any class missing from a split. Training refuses to start while a check fails.

**LoRA fine-tuning** (`tunewright train`). Uses [PEFT](https://github.com/huggingface/peft) to train low-rank adapters on the attention projections, and the pooling layer and classification head in full, with class-weighted loss, gradient clipping, a one-cycle learning rate and early stopping on validation macro-F1. Runs are reproducible: seeds are fixed, deterministic algorithms are on, and the base model is pinned to a commit (`--revision` for another). The length a ticket is cut at is saved with the tokenizer, so evaluation, serving and the export read exactly as much as training did. Output:

- `artifacts/adapter/` the adapter alone (a few MB), to version and ship on top of a shared base;
- `artifacts/model/` the adapter merged into the base, plus the tokenizer, which is what serving loads, so inference needs no PEFT;
- `artifacts/train_metrics.json` per-epoch loss and validation scores, trainable vs total parameters.

The default base is [snowflake-arctic-embed-xs](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs), 23 million parameters and small enough to train on a laptop CPU. It was trained to put the meaning of a text in its first token, which is the token the classifier reads. Any Hugging Face model id works; target modules are known for BERT, RoBERTa, DistilBERT and DeBERTa-v2. `--base tiny` builds a small untrained model and a word-level tokenizer from the training texts, fully offline, which is what the tests use:

```bash
tunewright train --base distilbert-base-uncased --learning-rate 2e-4 --epochs 4 --max-length 128
```

**Evaluation gate** (`tunewright evaluate`). Scores the held-out test split and writes `reports/eval.json` and `reports/eval.md` with macro-F1, per-class precision and recall, the confusion matrix, and the most common mistakes with an example each. It exits non-zero under `--min-macro-f1` (default 0.85), so CI blocks a model that got worse. `tunewright score` does the same for the separately written tickets (CI asks for 80%), and says what the review threshold buys: how many tickets nobody has to read, and how many of those go to the right team.

**Serving** ([serve.py](src/tunewright/serve.py)). Flask app factory behind gunicorn. Validates input (object shape, string fields, batch size, length), checks `x-api-key` in constant time and won't start without a key unless told to, logs each request with its latency, and marks predictions under `TUNEWRIGHT_REVIEW_BELOW` (default 0.6) with `needs_review: true` so they can go to a person instead of being routed automatically. A ticket too long to read whole comes back with `truncated: true`. `GET /healthz` lists the labels the loaded model knows.

**ONNX export** (`tunewright export`, [export.py](src/tunewright/export.py)). Exports the merged model to ONNX (any batch size and length), runs ONNX Runtime and PyTorch side by side on real test texts and refuses to write the files if their logits differ by more than 1e-4, then saves the vocabulary in id order and a `model.json` with the labels, special token ids, maximum length and review threshold. That is everything a runtime without PyTorch needs: the demo page tokenizes in JavaScript and runs the model with ONNX Runtime Web, served from the same site, and checks on load that it answers like the API container.

## The sample data

`data/raw/tickets.jsonl` holds 5,330 made-up tickets from [scripts/make_sample_data.py](scripts/make_sample_data.py). It is built to have the problems a real export has: HTML, e-mail addresses and phone numbers in the text, upper-case shouting, typos, subjects that say nothing, tickets about two things at once, empty tickets, unknown and inconsistently written labels, and tickets sent twice.

The export's test split comes from the same templates as its training split, so a high score there says little. [data/unseen/tickets.jsonl](data/unseen/tickets.jsonl) is the harder test: 90 made-up tickets an AI assistant wrote separately, in other words than the templates. `tunewright score` reports on them, and the demo page shows every one, mistakes included. Five training setups on three small base models were [compared](https://github.com/csjony/tunewright/blob/try-bases/.github/workflows/try.yml) on these 90, so take the score as slightly generous. Neither set is real customer data; expect other numbers on yours.

## Docker

```bash
make pipeline
docker build -t tunewright .
docker run -p 8000:8000 -e TUNEWRIGHT_API_KEY=change-me tunewright
```

The image installs CPU-only PyTorch and the serving packages, hash-checked; Spark, pandas and the training libraries stay out. It copies only the merged model and never calls Hugging Face.

## Tests and CI

```bash
make lint   # ruff, ruff format, mypy --strict
make test   # cleaning rules, Spark ETL, data checks, training, evaluation gate, API
```

GitHub Actions runs lint, the tests (with Java for Spark), then the full pipeline on the sample export, builds the serving image and checks that it answers a real request, rejects one without the key and refuses to start without one. Packages are locked, and the serving ones are checked for known holes. The data profile and evaluation report are posted to the run summary.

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
