"""Load a trained model directory and classify ticket text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]
    truncated: bool = False  # the end of a long ticket wasn't read


class Classifier:
    def __init__(self, model_dir: str | Path, max_length: int | None = None, device: str | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()
        self.max_length = max_length or self.tokenizer.model_max_length
        id2label = self.model.config.id2label
        self.labels = [id2label[i] for i in range(len(id2label))]

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 64) -> list[Prediction]:
        out: list[Prediction] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            cut = [bool(e.overflowing) for e in enc.encodings]
            probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu()
            for row, truncated in zip(probs, cut, strict=True):
                best = int(row.argmax())
                out.append(
                    Prediction(
                        label=self.labels[best],
                        confidence=round(float(row[best]), 4),
                        scores={label: round(float(p), 4) for label, p in zip(self.labels, row, strict=True)},
                        truncated=truncated,
                    )
                )
        return out
