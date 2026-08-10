FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FRAUDSHIELD_MODEL_PATH=/app/artifacts/model.joblib \
    FRAUDSHIELD_AUDIT_DB=/app/data/fraudshield-audit.db \
    FRAUDSHIELD_ENVIRONMENT=container \
    FRAUDSHIELD_LOG_FORMAT=json

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN addgroup --system --gid 10001 fraudshield \
    && adduser --system --uid 10001 --ingroup fraudshield fraudshield \
    && mkdir -p /app/artifacts /app/data \
    && chown -R fraudshield:fraudshield /app/artifacts /app/data

USER fraudshield
ARG DEMO_TRAINING_ROWS=50000
RUN fraudshield-train \
    --rows "${DEMO_TRAINING_ROWS}" \
    --artifact /app/artifacts/model.joblib \
    --report /tmp/evaluation.json

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "fraudshield.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
