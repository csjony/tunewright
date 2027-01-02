"""Flask API that serves the trained classifier.

POST /v1/classify takes one ticket or a batch, cleans the text with the same
rules as the training data, and returns the category, its confidence and a
``needs_review`` flag when the model is unsure, so low-confidence tickets can
go to a person instead of being routed automatically.
"""

from __future__ import annotations

import hmac
import logging
import os
import time
from pathlib import Path
from typing import Any

import torch
from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import HTTPException

from tunewright.predict import Classifier
from tunewright.text import ticket_text

log = logging.getLogger("tunewright.serve")


class BadRequest(Exception):
    pass


def _parse(payload: Any, max_batch: int, max_chars: int) -> list[str]:
    if not isinstance(payload, dict):
        raise BadRequest("body must be a JSON object")
    items = payload.get("tickets")
    if items is None:
        items = [payload]
    if not isinstance(items, list) or not items:
        raise BadRequest("'tickets' must be a non-empty list")
    if len(items) > max_batch:
        raise BadRequest(f"at most {max_batch} tickets per request")
    texts: list[str] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise BadRequest(f"ticket {i} must be an object")
        subject, body = item.get("subject", ""), item.get("body", "")
        if not isinstance(subject, str) or not isinstance(body, str):
            raise BadRequest(f"ticket {i}: subject and body must be strings")
        if len(subject) + len(body) > max_chars:
            raise BadRequest(f"ticket {i} is longer than {max_chars} characters")
        text = ticket_text(subject, body)
        if not text:
            raise BadRequest(f"ticket {i} has no text")
        texts.append(text)
    return texts


def create_app(
    model_dir: str | Path,
    api_key: str | None = None,
    review_below: float = 0.6,
    max_batch: int = 32,
    max_chars: int = 5000,
) -> Flask:
    app = Flask(__name__)
    classifier = Classifier(model_dir)
    # JSON may write a character as \uXXXX, six bytes.
    app.config["MAX_CONTENT_LENGTH"] = max_batch * (max_chars * 6 + 100)

    @app.before_request
    def _auth() -> Response | tuple[Response, int] | None:
        g.started = time.perf_counter()
        if request.path.startswith("/v1/") and api_key:
            given = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(given.encode(), api_key.encode()):
                return jsonify(error="unauthorized"), 401
        return None

    @app.after_request
    def _log(response: Response) -> Response:
        ms = (time.perf_counter() - g.get("started", time.perf_counter())) * 1000
        log.info("%s %s %s %.1fms", request.method, request.path, response.status_code, ms)
        return response

    @app.errorhandler(BadRequest)
    def _bad(err: BadRequest) -> tuple[Response, int]:
        return jsonify(error=str(err)), 400

    @app.errorhandler(HTTPException)
    def _http(err: HTTPException) -> tuple[Response, int]:
        return jsonify(error=err.name.lower()), err.code or 500

    @app.get("/healthz")
    def healthz() -> Response:
        return jsonify(status="ok", labels=classifier.labels)

    @app.post("/v1/classify")
    def classify() -> Response:
        texts = _parse(request.get_json(silent=True), max_batch, max_chars)
        results = [
            {
                "category": p.label,
                "confidence": p.confidence,
                "needs_review": p.confidence < review_below,
                "truncated": p.truncated,
                "scores": p.scores,
            }
            for p in classifier.predict(texts)
        ]
        return jsonify(results=results)

    return app


# gunicorn stops for good when a worker exits with this code; with any other it starts a new worker, again and again.
GUNICORN_BOOT_ERROR = 3


def app_from_env() -> Flask:
    """Entry point for gunicorn: ``gunicorn 'tunewright.serve:app_from_env()'``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    api_key = os.environ.get("TUNEWRIGHT_API_KEY") or None
    if api_key is None and os.environ.get("TUNEWRIGHT_OPEN") != "1":
        logging.error("set TUNEWRIGHT_API_KEY, or TUNEWRIGHT_OPEN=1 to answer anyone who can reach this port")
        raise SystemExit(GUNICORN_BOOT_ERROR)
    # Each worker would otherwise use every core, and together they'd be slower than one.
    workers = int(os.environ.get("WEB_CONCURRENCY", "1"))
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // workers))
    return create_app(
        model_dir=os.environ.get("TUNEWRIGHT_MODEL_DIR", "artifacts/model"),
        api_key=api_key,
        review_below=float(os.environ.get("TUNEWRIGHT_REVIEW_BELOW", "0.6")),
    )
