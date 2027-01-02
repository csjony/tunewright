from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from tunewright.evaluate import routed_alone
from tunewright.evaluate import run as run_eval
from tunewright.predict import Classifier
from tunewright.serve import app_from_env, create_app
from tunewright.train import trim

pytestmark = pytest.mark.slow


def test_training_writes_adapter_and_merged_model(trained: tuple[Path, dict[str, Any]]) -> None:
    out, metrics = trained
    assert (out / "adapter" / "adapter_config.json").exists()
    assert (out / "model" / "config.json").exists()
    assert (out / "train_metrics.json").exists()
    assert 0 < metrics["trainable_share"] < 0.2  # LoRA trains a small part of the model
    losses = [h["train_loss"] for h in metrics["history"]]
    assert losses[-1] < losses[0]
    assert metrics["best_val_macro_f1"] > 0.7


def test_classifier_and_eval_gate(
    trained: tuple[Path, dict[str, Any]], sample_frame: pd.DataFrame, tmp_path: Path
) -> None:
    out, metrics = trained
    clf = Classifier(out / "model")
    assert clf.labels == metrics["labels"]
    billing = sample_frame[(sample_frame["split"] == "train") & (sample_frame["label"] == "billing")]
    preds = clf.predict(billing["text"].head(10).tolist())
    assert sum(p.label == "billing" for p in preds) >= 6
    pred = preds[0]
    assert abs(sum(pred.scores.values()) - 1) < 1e-3

    passed = run_eval(sample_frame, out / "model", tmp_path, min_macro_f1=0.5)
    assert passed.passed
    assert (tmp_path / "eval.md").exists()
    failed = run_eval(sample_frame, out / "model", tmp_path, min_macro_f1=1.01)
    assert not failed.passed


@pytest.fixture(scope="module")
def client(trained: tuple[Path, dict[str, Any]]) -> Any:
    app = create_app(trained[0] / "model", api_key="secret", review_below=0.999)
    return app.test_client()


def test_health_needs_no_key(client: Any) -> None:
    res = client.get("/healthz")
    assert res.status_code == 200
    assert "billing" in res.get_json()["labels"]


def test_classify_single_and_batch(
    client: Any, sample_frame: pd.DataFrame, trained: tuple[Path, dict[str, Any]]
) -> None:
    headers = {"x-api-key": "secret"}
    one = client.post(
        "/v1/classify", json={"subject": "Where is my order", "body": "Order #12345 has not arrived"}, headers=headers
    )
    assert one.status_code == 200
    [result] = one.get_json()["results"]
    assert set(result) == {"category", "confidence", "needs_review", "scores", "truncated"}
    assert result["category"] in result["scores"]

    # Through the API, tickets get the same answer as calling the model directly,
    # and the model does far better than chance (1 in 5) on tickets it was trained on.
    seen = sample_frame[(sample_frame["split"] == "train") & ~sample_frame["text"].str.contains("<")]
    picks = seen.groupby("label").head(4)
    batch = client.post("/v1/classify", json={"tickets": [{"body": t} for t in picks["text"]]}, headers=headers)
    got = [r["category"] for r in batch.get_json()["results"]]
    direct = [p.label for p in Classifier(trained[0] / "model").predict(picks["text"].tolist())]
    assert got == direct
    correct = sum(g == want for g, want in zip(got, picks["label"], strict=True))
    assert correct >= 0.6 * len(picks)


def test_low_confidence_is_flagged_for_review(client: Any) -> None:
    res = client.post("/v1/classify", json={"body": "hello, question about my thing"}, headers={"x-api-key": "secret"})
    assert res.get_json()["results"][0]["needs_review"] is True


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([1, 2], "JSON object"),
        ({"tickets": []}, "non-empty"),
        ({"tickets": [{"body": "x"}] * 33}, "at most 32"),
        ({"subject": 3}, "must be strings"),
        ({"body": "<p></p>"}, "no text"),
        ({"body": "x" * 6000}, "longer than"),
        (None, "JSON object"),
    ],
)
def test_bad_requests(client: Any, payload: Any, message: str) -> None:
    res = client.post("/v1/classify", json=payload, headers={"x-api-key": "secret"})
    assert res.status_code == 400
    assert message in res.get_json()["error"]


def test_a_full_batch_in_any_script_fits(client: Any) -> None:
    batch = {"tickets": [{"body": "\u0995 " * 2500}] * 32}  # Bengali: six bytes a letter in this JSON
    res = client.post("/v1/classify", json=batch, headers={"x-api-key": "secret"})
    assert res.status_code == 200
    # Far more than is read, and the answer says so.
    assert all(r["truncated"] for r in res.get_json()["results"])
    short = client.post("/v1/classify", json={"body": "my card was charged twice"}, headers={"x-api-key": "secret"})
    assert short.get_json()["results"][0]["truncated"] is False


def test_every_refusal_is_json(client: Any) -> None:
    headers = {"x-api-key": "secret"}
    for res, status in [
        (client.get("/nope"), 404),
        (client.get("/v1/classify", headers=headers), 405),
        (client.post("/v1/classify", data=b"x" * 2_000_000, content_type="application/json", headers=headers), 413),
    ]:
        assert res.status_code == status
        assert res.get_json()["error"]


def test_will_not_start_open_by_accident(
    trained: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("TUNEWRIGHT_MODEL_DIR", str(trained[0] / "model"))
    monkeypatch.delenv("TUNEWRIGHT_API_KEY", raising=False)
    monkeypatch.delenv("TUNEWRIGHT_OPEN", raising=False)
    with pytest.raises(SystemExit) as stopped:
        app_from_env()
    assert stopped.value.code == 3  # gunicorn's "don't start another worker"
    assert "set TUNEWRIGHT_API_KEY" in caplog.text
    monkeypatch.setenv("TUNEWRIGHT_OPEN", "1")
    assert app_from_env().test_client().post("/v1/classify", json={"body": "where is my parcel"}).status_code == 200


def test_reads_as_much_of_a_ticket_as_training_did(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    from tunewright.train import TrainConfig, train

    train(sample_frame.head(200), TrainConfig(epochs=1, max_length=24), tmp_path)
    clf = Classifier(tmp_path / "model")
    assert clf.max_length == 24
    assert [p.truncated for p in clf.predict(["card " * 22, "card " * 23])] == [False, True]


def test_what_the_review_threshold_buys() -> None:
    got = routed_alone([True, False, True, True], [0.9, 0.7, 0.5, 0.6], review_below=0.6)
    assert got == {"review_below": 0.6, "share": 0.75, "accuracy": pytest.approx(2 / 3)}
    assert routed_alone([True], [0.1], 0.6)["accuracy"] == 0.0


def test_requires_api_key(client: Any) -> None:
    assert client.post("/v1/classify", json={"body": "help"}).status_code == 401
    assert client.post("/v1/classify", json={"body": "help"}, headers={"x-api-key": "nope"}).status_code == 401


def test_onnx_export_answers_like_pytorch(
    trained: tuple[Path, dict[str, Any]], sample_frame: pd.DataFrame, tmp_path: Path
) -> None:
    pytest.importorskip("onnxruntime")
    import json

    from tunewright.export import export_onnx

    out, metrics = trained
    texts = sample_frame["text"].head(24).tolist()
    meta = export_onnx(out / "model", tmp_path, texts, review_below=0.7)

    assert meta["labels"] == metrics["labels"]
    assert meta["max_logit_diff"] < 1e-4
    assert meta["review_below"] == 0.7
    vocab = json.loads((tmp_path / "vocab.json").read_text())
    assert vocab[meta["special"]["cls"]] == "[CLS]"
    assert vocab[meta["special"]["unk"]] == "[UNK]"
    assert (tmp_path / "model.onnx").stat().st_size == meta["bytes"]


def test_trim_cuts_padding_but_no_words() -> None:
    ids = torch.tensor([[5, 6, 7, 0, 0], [5, 0, 0, 0, 0]])
    mask = (ids > 0).long()
    short, short_mask = trim(ids, mask)
    assert short.tolist() == [[5, 6, 7], [5, 0, 0]]
    assert short_mask.sum() == mask.sum()
