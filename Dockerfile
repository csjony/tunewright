# Serving image. Build after `make pipeline` so artifacts/model exists.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only torch keeps the image small; serving a model this size needs no GPU.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

RUN useradd --uid 10001 --no-create-home tunewright
# The trainer writes weights readable by their owner only, so the service user owns the copy.
COPY --chown=tunewright artifacts/model ./model
USER tunewright
ENV TUNEWRIGHT_MODEL_DIR=/app/model PORT=8000 HF_HOME=/tmp/hf HOME=/tmp
EXPOSE 8000
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 2 --timeout 60 'tunewright.serve:app_from_env()'"]
