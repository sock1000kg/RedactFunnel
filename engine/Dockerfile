FROM python:3.11-slim

# Prevent Python from writing .pyc and buffer stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install system dependencies for OpenCV (headless), FFmpeg, and media operations
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (uid 10001) and configure directory permissions for Kubernetes securityContext
RUN useradd -u 10001 -m -s /bin/bash appuser && \
    mkdir -p /home/appuser/.config /home/appuser/.cache && \
    chown -R appuser:appuser /app /home/appuser

# Install Python dependencies from the single root pyproject.toml + uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# Run build steps that populate /app as uid 10001 to avoid OverlayFS chown copy-up duplication
USER 10001

COPY --chown=10001:10001 pyproject.toml uv.lock ./
ARG RUNTIME=cpu
RUN if [ "$RUNTIME" = "gpu" ]; then \
      uv sync --frozen --no-dev --no-cache --extra gpu --no-install-package onnxruntime; \
    elif [ "$RUNTIME" = "cpu" ]; then \
      uv sync --frozen --no-dev --no-cache --extra cpu; \
    else \
      echo "Invalid RUNTIME='$RUNTIME' (expected 'cpu' or 'gpu')" >&2 && exit 1; \
    fi

# Copy source code and local model weights (pods run completely offline)
COPY --chown=10001:10001 engine/src/ /app/src/
COPY --chown=10001:10001 engine/models/ /app/models/

# Default entrypoint
CMD ["python", "-m", "src.main"]
