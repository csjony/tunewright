"""Builds the demo page from this run's model, reports and real answers from the serving API.

Writes ``index.html``, ``app.js``, ``demo.css`` and ``data.json`` to the output
directory; ``tunewright export`` has already put the ONNX model in ``<out>/model``.

Usage: python demo/build.py <api-url> <api-key> <out-dir>
"""

import html
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import markdown

from tunewright.predict import Classifier
from tunewright.profile import load_split_frame

HERE = Path(__file__).parent
MAX_TEST_ROWS = 800


def classify(api: str, key: str, tickets: list[dict]) -> list[dict]:
    req = urllib.request.Request(
        f"{api}/v1/classify",
        data=json.dumps({"tickets": tickets}).encode(),
        headers={"content-type": "application/json", "x-api-key": key},
    )
    # The local API the workflow started.
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["results"]


def main() -> None:
    api, key, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)

    tickets = json.loads((HERE / "tickets.json").read_text())
    answers = classify(api, key, tickets)

    frame = load_split_frame("data/processed")
    test = frame[frame["split"] == "test"].reset_index(drop=True).head(MAX_TEST_ROWS)
    preds = Classifier("artifacts/model").predict(test["text"].tolist())

    data = {
        "examples": [t | {"api": a} for t, a in zip(tickets, answers, strict=True)],
        "test": [
            {"text": text, "label": label, "predicted": p.label, "confidence": p.confidence}
            for text, label, p in zip(test["text"], test["label"], preds, strict=True)
        ],
        "eval": json.loads(Path("reports/eval.json").read_text()),
        "profile": json.loads(Path("reports/profile.json").read_text()),
        "etl": json.loads(Path("data/processed/etl_stats.json").read_text()),
        "train": {
            k: v
            for k, v in json.loads(Path("artifacts/train_metrics.json").read_text()).items()
            if k in ("history", "best_val_macro_f1", "epochs_run", "trainable_share", "seconds", "labels")
        },
    }
    (out / "data.json").write_text(json.dumps(data))

    reports = "".join(
        markdown.markdown(Path(f"reports/{name}.md").read_text(), extensions=["tables"]) for name in ("eval", "profile")
    )
    page = (HERE / "index.html").read_text().replace("{{REPORTS}}", reports)
    (out / "index.html").write_text(page)
    for name in ("demo.css", "app.js"):
        shutil.copy(HERE / name, out / name)
    print(f"demo: {len(data['test'])} test predictions, {len(tickets)} API answers -> {html.escape(str(out))}")


if __name__ == "__main__":
    main()
