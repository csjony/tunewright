"""Base model, tokenizer and LoRA setup.

``base="tiny"`` builds a small BERT-style model and a WordPiece tokenizer from
the training texts (word-level), fully offline. Tests and CI use it so the whole pipeline
runs in a minute on a CPU. Any other value is a Hugging Face model id (for
example ``distilbert-base-uncased``) and is downloaded on first use.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
)

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

# Attention projections to adapt, and the task head to train in full, per family.
LORA_TARGETS: dict[str, tuple[list[str], list[str]]] = {
    "bert": (["query", "value"], ["pooler", "classifier"]),
    "roberta": (["query", "value"], ["classifier"]),
    "distilbert": (["q_lin", "v_lin"], ["pre_classifier", "classifier"]),
    "deberta-v2": (["query_proj", "value_proj"], ["classifier", "pooler"]),
}
# A randomly initialised base has no knowledge to keep, so the tiny model adapts more layers.
TINY_TARGETS = (["query", "key", "value", "dense"], ["classifier"])


def base_commit(base: str, revision: str | None) -> str | None:
    """The commit of the downloaded base model: the cache keeps each one in a folder named after it."""
    if base == "tiny" or Path(base).exists():
        return None
    path = try_to_load_from_cache(base, "config.json", revision=revision)
    return Path(path).parent.name if isinstance(path, str) else None


def build_tiny_tokenizer(texts: Iterable[str], vocab_size: int = 4000, min_count: int = 2) -> PreTrainedTokenizerFast:
    """Word-level tokenizer built from the training texts.

    The vocabulary is chosen in Python and sorted by (count, token), so the same
    texts always give the same token ids and training runs are reproducible.
    """
    normalizer = normalizers.BertNormalizer(lowercase=True)
    pre = pre_tokenizers.BertPreTokenizer()
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(word for word, _ in pre.pre_tokenize_str(normalizer.normalize_str(text)))
    words = sorted((w for w, n in counts.items() if n >= min_count), key=lambda w: (-counts[w], w))
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS + words[: vocab_size - len(SPECIAL_TOKENS)])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.normalizer = normalizer
    tok.pre_tokenizer = pre
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=256,
    )


def load_base(
    base: str, labels: Sequence[str], train_texts: Iterable[str] | None = None, revision: str | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    id2label = dict(enumerate(labels))
    label2id = {label: i for i, label in id2label.items()}
    if base == "tiny":
        if train_texts is None:
            raise ValueError("the tiny base builds its tokenizer from the training texts")
        tiny_tok = build_tiny_tokenizer(train_texts)
        config = BertConfig(  # type: ignore[call-arg]
            vocab_size=len(tiny_tok),
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=256,
            num_labels=len(labels),
            id2label=id2label,
            label2id=label2id,
            pad_token_id=tiny_tok.pad_token_id,
        )
        return BertForSequenceClassification(config), tiny_tok
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, revision=revision, num_labels=len(labels), id2label=id2label, label2id=label2id
    )
    return model, tokenizer


def lora_targets(model: PreTrainedModel, tiny: bool) -> tuple[list[str], list[str]]:
    if tiny:
        return TINY_TARGETS
    model_type = getattr(model.config, "model_type", "")
    if model_type not in LORA_TARGETS:
        raise ValueError(f"no LoRA target modules known for model type '{model_type}'; pass them in the config")
    return LORA_TARGETS[model_type]


def with_lora(
    model: PreTrainedModel,
    r: int,
    alpha: int,
    dropout: float,
    target_modules: list[str],
    modules_to_save: list[str],
) -> PeftModel:
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
    )
    return get_peft_model(model, config)


def trainable_share(model: PeftModel) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
