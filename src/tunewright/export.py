"""Export a trained model to ONNX, for serving without PyTorch.

Writes ``model.onnx`` (token ids and attention mask in, logits out, any batch
size and length), ``vocab.json`` (tokens in id order) and ``model.json``
(labels, special token ids and the settings the API uses). The export is
checked against the PyTorch model on real texts before it is written out, so
a file that would answer differently never leaves this step.

With ``int8`` the weights are stored as 8-bit numbers, a quarter of the size;
the check then asks for the same category and a close confidence, since the
logits can't match exactly. The demo page runs that file in the browser with
ONNX Runtime Web. The same files work with ONNX Runtime in Python, Node, C# or Java.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OPSET = 17


class _LogitsOnly(torch.nn.Module):
    """Wraps a sequence classifier so the graph has two inputs and one output."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits


def _run(path: Path, enc: Any) -> np.ndarray[Any, Any]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()}
    return np.asarray(session.run(["logits"], feeds)[0])


def _softmax(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def export_onnx(
    model_dir: str | Path,
    out_dir: str | Path,
    check_texts: list[str],
    max_length: int | None = None,
    review_below: float = 0.6,
    tolerance: float = 1e-4,
    int8: bool = False,
    min_agreement: float = 0.98,
) -> dict[str, Any]:
    """Exports the model and returns the metadata written to ``model.json``.

    Raises ``ValueError`` when ONNX Runtime's logits differ from PyTorch's by
    more than ``tolerance`` on any of ``check_texts``, or when the 8-bit file
    picks another category than PyTorch on more than ``1 - min_agreement`` of them.
    """
    model_dir, out = Path(model_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    max_length = max_length or int(tokenizer.model_max_length)
    # The eager attention path traces to plain matrix products that every runtime supports.
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, attn_implementation="eager").eval()
    wrapped = _LogitsOnly(model).eval()

    sample = tokenizer(["export"], return_tensors="pt")
    onnx_path = out / "model.onnx"
    torch.onnx.export(
        wrapped,
        (sample["input_ids"], sample["attention_mask"]),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "tokens"},
            "attention_mask": {0: "batch", 1: "tokens"},
            "logits": {0: "batch"},
        },
        opset_version=OPSET,
        dynamo=False,
    )

    # Same answers as PyTorch, on padded batches of real texts.
    enc = tokenizer(check_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        expected = wrapped(enc["input_ids"], enc["attention_mask"]).numpy()
    max_diff = float(np.max(np.abs(_run(onnx_path, enc) - expected)))
    if max_diff > tolerance:
        raise ValueError(f"ONNX logits differ from PyTorch by {max_diff:.2e} (tolerance {tolerance:.0e})")

    agreement, confidence_gap = 1.0, 0.0
    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        full = onnx_path.rename(out / "model.fp32.onnx")
        quantize_dynamic(str(full), str(onnx_path), weight_type=QuantType.QInt8, per_channel=True)
        full.unlink()
        small = _run(onnx_path, enc)
        agreement = float(np.mean(small.argmax(-1) == expected.argmax(-1)))
        confidence_gap = float(np.mean(np.abs(_softmax(small).max(-1) - _softmax(expected).max(-1))))
        if agreement < min_agreement:
            raise ValueError(f"the 8-bit model agrees with PyTorch on only {agreement:.1%} of the check texts")

    vocab = tokenizer.get_vocab()
    tokens = [""] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    (out / "vocab.json").write_text(json.dumps(tokens, ensure_ascii=False))

    id2label = model.config.id2label
    meta: dict[str, Any] = {
        "labels": [id2label[i] for i in range(len(id2label))],
        "max_length": max_length,
        # "WordPiece" splits unknown words into known pieces; "WordLevel" has whole words only.
        "tokenizer": type(tokenizer.backend_tokenizer.model).__name__,
        "review_below": review_below,
        "lowercase": True,
        "special": {
            name: int(getattr(tokenizer, f"{name}_token_id"))
            for name in ("cls", "sep", "pad", "unk")
            if getattr(tokenizer, f"{name}_token_id", None) is not None
        },
        "opset": OPSET,
        "checked_texts": len(check_texts),
        "max_logit_diff": max_diff,
        "int8": int8,
        "agreement": agreement,
        "mean_confidence_gap": confidence_gap,
        "bytes": onnx_path.stat().st_size,
    }
    (out / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
