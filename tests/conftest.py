from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Short, plain tickets that the tiny offline model can learn in seconds.
RAW = ROOT / "tests" / "fixtures" / "tickets.jsonl"


@pytest.fixture(scope="session")
def spark() -> Iterator[object]:
    from tunewright.etl import spark_session

    session = spark_session("tunewright-tests")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def sample_frame() -> pd.DataFrame:
    """A small split frame built with the Python cleaning path (no Spark), for training tests."""
    from tunewright.text import normalize_label, ticket_text

    rows = []
    seen: set[str] = set()
    with RAW.open() as fh:
        for line in fh:
            raw = json.loads(line)
            label = normalize_label(raw["category"])
            text = ticket_text(raw["subject"], raw["body"])
            if label is None or len(text) < 12 or text in seen:
                continue
            seen.add(text)
            rows.append({"text": text, "label": label})
            if len(rows) >= 1200:
                break
    frame = pd.DataFrame(rows)
    frame["split"] = ["validation" if i % 7 == 0 else "test" if i % 7 == 1 else "train" for i in range(len(frame))]
    return frame


@pytest.fixture(scope="session")
def trained(tmp_path_factory: pytest.TempPathFactory, sample_frame: pd.DataFrame) -> tuple[Path, dict[str, object]]:
    from tunewright.train import TrainConfig, train

    out = tmp_path_factory.mktemp("artifacts")
    metrics = train(sample_frame, TrainConfig(epochs=8, batch_size=32, seed=3), out)
    return out, metrics
