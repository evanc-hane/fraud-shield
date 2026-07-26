FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRAUDSHIELD_MODEL_PATH=/app/artifacts/model.joblib

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY artifacts ./artifacts
RUN fraudshield-train \
    --rows 50000 \
    --artifact artifacts/model.joblib \
    --report /tmp/evaluation.json

EXPOSE 8000
CMD ["uvicorn", "fraudshield.api:app", "--host", "0.0.0.0", "--port", "8000"]
