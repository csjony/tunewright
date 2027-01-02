from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tunewright import etl
from tunewright.text import ticket_text

pytestmark = pytest.mark.filterwarnings("ignore")

TRICKY = [
    ("Re: <b>Invoice</b>", "Write to x.y@corp.example.org or +44 20 7946 0958"),
    ("", "   <div>only body</div>  "),
    ("SSO", "see https://login.example.com/x?y=1 ... then fails"),
    ("Hello.", ". . trailing dots . ."),
    # What mail programs put between words, and what only looks like markup.
    ("Invoice\u00a07", "a\u00a0no-break\u2003space,\u200ba zero-width one\u3000and a wide one"),
    ("Entities", "Tom &amp; Jerry&nbsp;Ltd paid &lt;5 euro &amp;amp; don&#39;t know why"),
    ("Styled", '<style>p { color: red }</style><p style="' + "margin:0;" * 90 + '">hello there</p>'),
    ("Slow", "under < 5 minutes and > 3 would be fine"),
    ("Call 555.123.4567", "or write to card 4000 0000 0000 0002, id \u0663\u0664\u0665"),
    ("\u0130stanbul \u039f\u0394\u039f\u03a3", "CAF\u00c9 \u00dcBER stra\u00dfe order"),
]


def _frame(spark: Any, rows: list[dict[str, str | None]]) -> Any:
    return spark.createDataFrame(rows, schema=etl.RAW_SCHEMA)


def _row(i: int, subject: str, body: str, category: str | None, created: str = "2026-03-01T10:00:00+00:00") -> dict:
    return {
        "ticket_id": f"T{i}",
        "created_at": created,
        "channel": "email",
        "subject": subject,
        "body": body,
        "category": category,
    }


def test_spark_and_python_clean_text_the_same_way(spark: Any) -> None:
    rows = [_row(i, s, b, "billing") for i, (s, b) in enumerate(TRICKY)]
    df, _ = etl.transform(_frame(spark, rows))
    got = {r["ticket_id"]: r["text"] for r in df.collect()}
    for i, (subject, body) in enumerate(TRICKY):
        expected = ticket_text(subject, body)
        if len(expected) >= 12:
            assert got[f"T{i}"] == expected


def test_drops_bad_rows_and_keeps_first_duplicate(spark: Any) -> None:
    rows = [
        _row(1, "Charged twice", "Please refund the second payment", "Billing", "2026-03-02T00:00:00+00:00"),
        _row(2, "Charged twice", "Please refund the second payment", "billing issue", "2026-03-01T00:00:00+00:00"),
        _row(3, "Hi", "", "bug"),
        _row(4, "Dark mode", "would love a dark mode please", "other"),
        _row(5, "Dark mode", "would love a dark mode please", None),
        _row(6, "Export crashes", "the csv export crashes every time", "Bug"),
    ]
    df, stats = etl.transform(_frame(spark, rows))
    out = {r["ticket_id"]: r for r in df.collect()}
    assert set(out) == {"T2", "T6"}
    assert out["T6"]["label"] == "bug_report"
    assert stats == {
        "input_rows": 6,
        "dropped_unknown_label": 2,
        "dropped_too_short": 1,
        "dropped_duplicates": 1,
        "output_rows": 2,
    }


def test_an_unreadable_date_does_not_stop_the_job(spark: Any) -> None:
    rows = [
        _row(1, "Charged twice", "Please refund the second payment", "billing", "yesterday, I think"),
        _row(2, "Charged twice", "Please refund the second payment", "billing", "2026-03-01T00:00:00+00:00"),
        _row(3, "Export crashes", "the csv export crashes every time", "bug", ""),
    ]
    df, stats = etl.transform(_frame(spark, rows))
    out = {r["ticket_id"]: r for r in df.collect()}
    assert set(out) == {"T2", "T3"}  # a ticket with a date counts as the first of two
    assert out["T3"]["created_at"] is None
    assert stats["output_rows"] == 2


def test_split_is_deterministic_and_by_text(spark: Any) -> None:
    rows = [_row(i, f"Ticket {i}", f"something broke in module {i * 7}", "bug") for i in range(300)]
    first, _ = etl.transform(_frame(spark, rows))
    second, _ = etl.transform(_frame(spark, list(reversed(rows))))
    a = {r["text"]: r["split"] for r in first.collect()}
    b = {r["text"]: r["split"] for r in second.collect()}
    assert a == b
    counts = pd.Series(list(a.values())).value_counts()
    assert set(counts.index) == {"train", "validation", "test"}
    assert 0.65 < counts["train"] / len(a) < 0.95


def test_split_ratios_are_validated() -> None:
    with pytest.raises(ValueError, match="split percentages"):
        etl.SplitRatios(train=95, validation=10)


def test_run_writes_partitioned_parquet_and_stats(spark: Any, tmp_path: Path) -> None:
    raw = tmp_path / "raw.jsonl"
    rows = [_row(i, f"Order {i} late", f"order #{10000 + i} has not arrived yet", "delivery") for i in range(40)]
    raw.write_text("\n".join(json.dumps(r) for r in rows))
    stats = etl.run(raw, tmp_path / "out", spark=spark)
    frame = pd.read_parquet(tmp_path / "out" / "tickets")
    assert len(frame) == stats["output_rows"] == 40
    assert set(frame["label"]) == {"shipping"}
    assert json.loads((tmp_path / "out" / "etl_stats.json").read_text())["input_rows"] == 40
