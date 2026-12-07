# Multi-stage lightweight Python Dockerfile for batch scoring (mirrors GCP Cloud Run Job)
FROM python:3.11-slim AS base

# Prevent Python from writing .pyc and buffer output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies (build-essential, libgomp1 for LightGBM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and pre-trained model artifacts
COPY src/ ./src/
COPY artifacts/ ./artifacts/

# Default input/output directories configured for cloud mounts or local bind mounts
ENV INPUT_PATH=/app/data/test.csv
ENV OUTPUT_PATH=/app/artifacts/predictions.csv
ENV MODEL_PATH=/app/artifacts/pipeline.joblib
ENV METRICS_PATH=/app/artifacts/metrics.json

# Entrypoint runs batch prediction CLI
ENTRYPOINT ["python", "src/predict.py"]
CMD ["--input", "/app/data/test.csv", "--output", "/app/artifacts/predictions.csv"]
