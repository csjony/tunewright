"""LoRA fine-tuning loop with class weights and early stopping on validation macro-F1.

Writes three things to the output directory:

- ``adapter/``: the LoRA weights alone (small, what you would version and ship
  on top of a shared base),
- ``model/``: the adapter merged into the base, plus the tokenizer, which is
  what serving loads (no PEFT needed at inference time),
- ``train_metrics.json``: per-epoch loss and validation scores.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tunewright.model import base_commit, load_base, lora_targets, trainable_share, with_lora


@dataclass
class TrainConfig:
    base: str = "tiny"
    revision: str | None = None  # the commit of the base model, so it can't change under a build
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    max_length: int = 96
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    patience: int = 3
    seed: int = 13
    target_modules: list[str] | None = None
    modules_to_save: list[str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _encode(tokenizer: Any, texts: list[str], labels: list[int], max_length: int) -> TensorDataset:
    enc = tokenizer(texts, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.long))


def class_weights(labels: list[int], n_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def trim(input_ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cuts a batch to its longest text: most tickets are short, and padding costs as much as words."""
    longest = max(int(mask.sum(dim=1).max()), 1)
    return input_ids[:, :longest], mask[:, :longest]


@torch.no_grad()
def predict_ids(model: nn.Module, loader: DataLoader[Any], device: torch.device) -> list[int]:
    model.eval()
    out: list[int] = []
    for input_ids, mask, _ in loader:
        input_ids, mask = trim(input_ids, mask)
        logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
        out.extend(logits.argmax(dim=-1).tolist())
    return out


def train(frame: pd.DataFrame, cfg: TrainConfig, output_dir: str | Path) -> dict[str, Any]:
    seed_everything(cfg.seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_df = frame[frame["split"] == "train"]
    val_df = frame[frame["split"] == "validation"]
    if train_df.empty or val_df.empty:
        raise ValueError("need both train and validation rows")

    labels = sorted(frame["label"].unique())
    label_id = {label: i for i, label in enumerate(labels)}
    base_model, tokenizer = load_base(cfg.base, labels, train_df["text"].tolist(), cfg.revision)
    # Saved with the tokenizer, so evaluation, serving and the export read as much of a ticket as training did.
    tokenizer.model_max_length = cfg.max_length
    targets, to_save = lora_targets(base_model, tiny=cfg.base == "tiny")
    model = with_lora(
        base_model,
        r=cfg.lora_r,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules or targets,
        modules_to_save=cfg.modules_to_save or to_save,
    )
    trainable, total = trainable_share(model)
    device = _device()
    model.to(device)

    train_ids = [label_id[x] for x in train_df["label"]]
    val_ids = [label_id[x] for x in val_df["label"]]
    train_loader = DataLoader(
        _encode(tokenizer, train_df["text"].tolist(), train_ids, cfg.max_length),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    val_loader = DataLoader(
        _encode(tokenizer, val_df["text"].tolist(), val_ids, cfg.max_length), batch_size=cfg.batch_size * 2
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    steps = cfg.epochs * math.ceil(len(train_loader.dataset) / cfg.batch_size)  # type: ignore[arg-type]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.learning_rate, total_steps=max(steps, 1))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_ids, len(labels)).to(device))

    history: list[dict[str, float]] = []
    best_f1, best_state, stale = -1.0, None, 0
    started = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, batches = 0.0, 0
        for input_ids, mask, y in train_loader:
            input_ids, mask = trim(input_ids, mask)
            optimizer.zero_grad()
            logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
            loss = loss_fn(logits, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.item())
            batches += 1
        val_pred = predict_ids(model, val_loader, device)
        val_f1 = float(f1_score(val_ids, val_pred, average="macro"))
        history.append({"epoch": epoch, "train_loss": running / max(batches, 1), "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1, stale = val_f1, 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if "lora_" in k or "modules_to_save" in k
            }
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    model.save_pretrained(str(out / "adapter"))
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    metrics: dict[str, Any] = {
        "config": asdict(cfg),
        "labels": labels,
        "base_revision": base_commit(cfg.base, cfg.revision),
        "best_val_macro_f1": best_f1,
        "epochs_run": len(history),
        "history": history,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_share": round(trainable / total, 4),
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "seconds": round(time.perf_counter() - started, 1),
        "device": str(device),
    }
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
