FROM python:3.11-slim

# Install uv for fast dependency installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Install system build tools if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definitions first (for Docker layer caching)
COPY pyproject.toml uv.lock* ./

# Install project + ML/API/UI packages into system Python
ENV UV_HTTP_TIMEOUT=300
RUN uv pip install --system --no-cache \
    -e . \
    fastapi uvicorn httpx celery redis streamlit \
    sentence-transformers torch transformers peft bitsandbytes accelerate

# Copy application code & LoRA adapter
COPY src/ ./src/
COPY dashboard/ ./dashboard/
COPY adapters/ ./adapters/

# Default HuggingFace cache location (we'll mount a Docker volume here)
ENV HF_HOME=/root/.cache/huggingface
ENV PYTHONUNBUFFERED=1