import pandas as pd

from tunewright.profile import profile, to_markdown


def _frame(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["text", "label", "split"])


def _healthy() -> pd.DataFrame:
    rows = []
    for label in ("a", "b"):
        for split, n in (("train", 8), ("validation", 2), ("test", 2)):
            rows += [(f"{label} {split} text number {i}", label, split) for i in range(n)]
    return _frame(rows)


def test_healthy_frame_passes() -> None:
    result = profile(_healthy())
    assert result.ok, result.failures
    assert result.summary["counts"]["train"] == {"a": 8, "b": 8}
    assert "All checks passed" in to_markdown(result)


def test_catches_leakage_pii_missing_class_and_imbalance() -> None:
    frame = _healthy()
    frame.loc[len(frame)] = ["a train text number 0", "a", "test"]  # same text in two splits
    frame.loc[len(frame)] = ["contact bob@example.com", "a", "train"]
    frame = frame[~((frame["label"] == "b") & (frame["split"] == "test"))]
    result = profile(frame, min_per_class=9, max_imbalance=1.05)
    text = " | ".join(result.failures)
    assert not result.ok
    assert "more than one split" in text
    assert "e-mail" in text
    assert "split 'test' has no examples of: b" in text
    assert "only 8 training examples" in text
    assert "imbalance" in text
