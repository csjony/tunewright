"""Command line: etl, profile, train, evaluate, serve, or the whole pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

DEFAULTS = {
    "raw": "data/raw/tickets.jsonl",
    # Six layers and 23M parameters: small enough to train on a laptop CPU. It was taught to put a
    # sentence's meaning in the first token, which is the one the classifier reads.
    "base": "Snowflake/snowflake-arctic-embed-xs",
    # The commit the published model was trained from; a later push to the base model can't change a run.
    "revision": "d8c86521100d3556476a063fc2342036d45c106f",
    "unseen": "data/unseen/tickets.jsonl",
    "processed": "data/processed",
    "artifacts": "artifacts",
}


def _etl(args: argparse.Namespace) -> int:
    from tunewright import etl

    stats = etl.run(args.input, args.output)
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


def _profile(args: argparse.Namespace) -> int:
    from tunewright import profile

    result = profile.run(args.processed, args.reports)
    print(profile.to_markdown(result))
    return 0 if result.ok else 1


def _train(args: argparse.Namespace) -> int:
    from tunewright import profile
    from tunewright.train import TrainConfig, train

    frame = profile.load_split_frame(args.processed)
    checks = profile.profile(frame)
    if not checks.ok and not args.skip_checks:
        print("data checks failed, not training:\n- " + "\n- ".join(checks.failures), file=sys.stderr)
        return 1
    cfg = TrainConfig(
        base=args.base,
        revision=args.revision or (DEFAULTS["revision"] if args.base == DEFAULTS["base"] else None),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lora_r=args.lora_r,
        max_length=args.max_length,
    )
    metrics = train(frame, cfg, args.artifacts)
    print(json.dumps({k: metrics[k] for k in ("best_val_macro_f1", "epochs_run", "trainable_share", "seconds")}))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from tunewright import evaluate, profile

    frame = profile.load_split_frame(args.processed)
    result = evaluate.run(frame, Path(args.artifacts) / "model", args.reports, args.min_macro_f1)
    print(f"test macro-F1 {result.macro_f1:.3f} (gate {args.min_macro_f1})")
    return 0 if result.passed else 1


def _score(args: argparse.Namespace) -> int:
    from tunewright import evaluate

    result = evaluate.score_file(args.file, Path(args.artifacts) / "model", args.reports)
    for t in result["tickets"]:
        if t["predicted"] != t["category"]:
            print(f"{t['category']} read as {t['predicted']} ({t['confidence']:.2f}): {t['subject']} | {t['body']}")
    print(f"accuracy {result['accuracy']:.3f} on {len(result['tickets'])} tickets (gate {args.min_accuracy})")
    auto = result["auto"]
    print(f"{auto['share']:.0%} sure enough to route alone, {auto['accuracy']:.1%} of those right")
    return 0 if result["accuracy"] >= args.min_accuracy else 1


def _export(args: argparse.Namespace) -> int:
    from tunewright import profile
    from tunewright.export import export_onnx

    frame = profile.load_split_frame(args.processed)
    texts = frame[frame["split"] == "test"]["text"].head(256).tolist()
    meta = export_onnx(Path(args.artifacts) / "model", args.out, texts, max_length=args.max_length, int8=args.int8)
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("labels", "bytes", "checked_texts", "max_logit_diff", "agreement", "mean_confidence_gap")
            }
        )
    )
    return 0


def _serve(args: argparse.Namespace) -> int:
    from tunewright.serve import create_app

    app = create_app(Path(args.artifacts) / "model", api_key=args.api_key)
    app.run(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tunewright", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("etl", help="clean and split the raw export with Spark")
    p.add_argument("--input", default=DEFAULTS["raw"])
    p.add_argument("--output", default=DEFAULTS["processed"])
    p.set_defaults(func=_etl)

    p = sub.add_parser("profile", help="data checks with pandas")
    p.add_argument("--processed", default=DEFAULTS["processed"])
    p.add_argument("--reports", default="reports")
    p.set_defaults(func=_profile)

    p = sub.add_parser("train", help="LoRA fine-tune")
    p.add_argument("--processed", default=DEFAULTS["processed"])
    p.add_argument("--artifacts", default=DEFAULTS["artifacts"])
    p.add_argument("--base", default=DEFAULTS["base"], help="a Hugging Face model id, or 'tiny' (offline)")
    p.add_argument("--revision", help="commit of the base model on Hugging Face (the default base has one)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-length", type=int, default=96)
    p.add_argument("--skip-checks", action="store_true")
    p.set_defaults(func=_train)

    p = sub.add_parser("evaluate", help="score the test split and apply the gate")
    p.add_argument("--processed", default=DEFAULTS["processed"])
    p.add_argument("--artifacts", default=DEFAULTS["artifacts"])
    p.add_argument("--reports", default="reports")
    p.add_argument("--min-macro-f1", type=float, default=0.85)
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("score", help="score tickets written apart from the export")
    p.add_argument("file", nargs="?", default=DEFAULTS["unseen"])
    p.add_argument("--artifacts", default=DEFAULTS["artifacts"])
    p.add_argument("--reports", default="reports")
    p.add_argument("--min-accuracy", type=float, default=0.0)
    p.set_defaults(func=_score)

    p = sub.add_parser("export", help="export the model to ONNX, checked against PyTorch")
    p.add_argument("--processed", default=DEFAULTS["processed"])
    p.add_argument("--artifacts", default=DEFAULTS["artifacts"])
    p.add_argument("--out", default="artifacts/onnx")
    p.add_argument("--int8", action="store_true", help="store 8-bit weights, a quarter of the size")
    p.add_argument("--max-length", type=int, help="tokens read per ticket (default: as in training)")
    p.set_defaults(func=_export)

    p = sub.add_parser("serve", help="development server (use gunicorn in production)")
    p.add_argument("--artifacts", default=DEFAULTS["artifacts"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--api-key", default=None)
    p.set_defaults(func=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
