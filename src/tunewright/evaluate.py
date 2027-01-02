"""Held-out evaluation with a quality gate.

Scores the test split, writes a per-class report and a confusion matrix, lists
the most common mistakes with examples, and fails when macro-F1 is under the
gate, so CI blocks a model that got worse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from tunewright.predict import Classifier
from tunewright.text import ticket_text


@dataclass
class EvalResult:
    macro_f1: float
    report: dict[str, Any]
    confusion: pd.DataFrame
    mistakes: list[dict[str, Any]]
    passed: bool


def _markdown_table(confusion: pd.DataFrame) -> str:
    cols = [str(c) for c in confusion.columns]
    rows = ["| actual \\ predicted | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for label, row in confusion.iterrows():
        rows.append(f"| {label} | " + " | ".join(str(int(v)) for v in row) + " |")
    return "\n".join(rows)


def evaluate(frame: pd.DataFrame, model_dir: str | Path, min_macro_f1: float) -> EvalResult:
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    if test.empty:
        raise ValueError("the test split is empty")
    clf = Classifier(model_dir)
    preds = clf.predict(test["text"].tolist())
    test["predicted"] = [p.label for p in preds]
    test["confidence"] = [p.confidence for p in preds]

    macro = float(f1_score(test["label"], test["predicted"], average="macro"))
    report = classification_report(test["label"], test["predicted"], output_dict=True, zero_division=0)
    confusion = pd.crosstab(test["label"], test["predicted"], rownames=["actual"], colnames=["predicted"])
    wrong = test[test["label"] != test["predicted"]]
    mistakes = [
        {
            "actual": actual,
            "predicted": predicted,
            "count": len(group),
            "example": group.sort_values("confidence", ascending=False)["text"].iloc[0][:160],
        }
        for (actual, predicted), group in wrong.groupby(["label", "predicted"])
    ]
    mistakes.sort(key=lambda m: m["count"], reverse=True)
    return EvalResult(macro, report, confusion, mistakes[:10], passed=macro >= min_macro_f1)


def routed_alone(right: list[bool], confidence: list[float], review_below: float) -> dict[str, float]:
    """What the review threshold buys: the share of tickets nobody has to read, and how many of
    those go to the right team."""
    sure = [r for r, c in zip(right, confidence, strict=True) if c >= review_below]
    return {
        "review_below": review_below,
        "share": len(sure) / len(right),
        "accuracy": sum(sure) / len(sure) if sure else 0.0,
    }


def score_file(
    path: str | Path, model_dir: str | Path, report_dir: str | Path, review_below: float = 0.6
) -> dict[str, Any]:
    """Scores tickets from outside the data (one JSON object a line, with subject, body and
    category), written apart from it. The sample export is made from templates, so this is the
    better guide to how the model does on wording it hasn't seen."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = Classifier(model_dir).predict([ticket_text(r["subject"], r["body"]) for r in rows])
    tickets = [
        r | {"predicted": p.label, "confidence": p.confidence, "scores": p.scores}
        for r, p in zip(rows, preds, strict=True)
    ]
    actual, predicted = [t["category"] for t in tickets], [t["predicted"] for t in tickets]
    result = {
        "accuracy": sum(a == b for a, b in zip(actual, predicted, strict=True)) / len(tickets),
        "macro_f1": float(f1_score(actual, predicted, average="macro")),
        "auto": routed_alone(
            [a == b for a, b in zip(actual, predicted, strict=True)], [t["confidence"] for t in tickets], review_below
        ),
        "tickets": tickets,
    }
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "unseen.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def run(frame: pd.DataFrame, model_dir: str | Path, report_dir: str | Path, min_macro_f1: float) -> EvalResult:
    result = evaluate(frame, model_dir, min_macro_f1)
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "macro_f1": round(result.macro_f1, 4),
        "min_macro_f1": min_macro_f1,
        "passed": result.passed,
        "per_class": result.report,
        "confusion": result.confusion.to_dict(),
        "top_mistakes": result.mistakes,
    }
    (out / "eval.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Test-set evaluation",
        "",
        f"Macro-F1: {result.macro_f1:.3f} (gate {min_macro_f1:.2f}, {'passed' if result.passed else 'FAILED'})",
        "",
        "## Confusion matrix",
        "",
        _markdown_table(result.confusion),
        "",
        "## Most common mistakes",
        "",
    ]
    lines += [f"- {m['actual']} read as {m['predicted']} ({m['count']}): {m['example']}" for m in result.mistakes] or [
        "- None"
    ]
    (out / "eval.md").write_text("\n".join(lines) + "\n")
    return result
