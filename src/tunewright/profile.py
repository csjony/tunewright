"""Data checks with pandas before any training run.

Produces a profile (class balance per split, text lengths, imbalance) and a
list of failed checks. Training refuses to start when a check fails, so a bad
export is caught before it costs a training run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from tunewright.text import EMAIL

LEFTOVER_PII = re.compile(EMAIL + r"|\d{9,}")
SPLITS = ("train", "validation", "test")


@dataclass
class Profile:
    summary: dict[str, Any]
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def load_split_frame(processed_dir: str | Path) -> pd.DataFrame:
    """Read the partitioned Parquet written by the ETL job into one frame."""
    frame = pd.read_parquet(Path(processed_dir) / "tickets")
    frame["split"] = frame["split"].astype(str)
    return frame


def profile(frame: pd.DataFrame, min_per_class: int = 5, max_imbalance: float = 10.0) -> Profile:
    failures: list[str] = []
    lengths = frame["text"].str.len()
    counts = frame.groupby(["split", "label"]).size().unstack(fill_value=0)
    labels = sorted(frame["label"].unique())

    for split in SPLITS:
        if split not in counts.index:
            failures.append(f"split '{split}' is empty")
            continue
        missing = [label for label in labels if counts.loc[split].get(label, 0) == 0]
        if missing:
            failures.append(f"split '{split}' has no examples of: {', '.join(missing)}")

    train_counts = counts.loc["train"] if "train" in counts.index else pd.Series(dtype=int)
    if len(train_counts):
        for label, n in train_counts.items():
            if n >= min_per_class:
                continue
            failures.append(f"label '{label}' has only {n} training examples (minimum {min_per_class})")
        values = [int(v) for v in train_counts.to_numpy()]
        imbalance = max(values) / max(min(values), 1)
        if imbalance > max_imbalance:
            failures.append(f"class imbalance {imbalance:.1f}x is above the {max_imbalance:.0f}x limit")
    else:
        imbalance = float("nan")

    overlap = frame.groupby("text")["split"].nunique()
    leaked = int((overlap > 1).sum())
    if leaked:
        failures.append(f"{leaked} texts appear in more than one split")

    pii = int(frame["text"].str.contains(LEFTOVER_PII).sum())
    if pii:
        failures.append(f"{pii} texts still contain an e-mail address or long number")

    duplicates = int(frame.duplicated(subset=["text"]).sum())
    if duplicates:
        failures.append(f"{duplicates} duplicate texts")

    summary = {
        "rows": len(frame),
        "labels": labels,
        "counts": {split: {k: int(v) for k, v in row.items()} for split, row in counts.iterrows()},
        "train_imbalance_ratio": round(imbalance, 2),
        "text_chars": {
            "p50": float(lengths.quantile(0.5)),
            "p95": float(lengths.quantile(0.95)),
            "max": int(lengths.max()),
        },
        "texts_in_more_than_one_split": leaked,
        "texts_with_pii_left": pii,
    }
    return Profile(summary=summary, failures=failures)


def to_markdown(result: Profile) -> str:
    s = result.summary
    lines = ["# Data profile", "", f"Rows: {s['rows']}", ""]
    lines += ["| split | " + " | ".join(s["labels"]) + " |", "|---" * (len(s["labels"]) + 1) + "|"]
    for split, row in s["counts"].items():
        lines.append(f"| {split} | " + " | ".join(str(row.get(label, 0)) for label in s["labels"]) + " |")
    lines += [
        "",
        f"Train imbalance (largest / smallest class): {s['train_imbalance_ratio']}x",
        f"Text length in characters: median {s['text_chars']['p50']:.0f}, p95 {s['text_chars']['p95']:.0f}",
        "",
        "## Checks",
        "",
    ]
    lines += [f"- FAIL: {f}" for f in result.failures] or ["- All checks passed"]
    return "\n".join(lines) + "\n"


def run(processed_dir: str | Path, report_dir: str | Path) -> Profile:
    result = profile(load_split_frame(processed_dir))
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"summary": result.summary, "failures": result.failures}
    (out / "profile.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out / "profile.md").write_text(to_markdown(result))
    return result
