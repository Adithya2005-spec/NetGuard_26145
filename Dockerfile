# =============================================================================
# Dockerfile
# Phase 5 — Cloud Run & Render Deployment
# NTRO Non-IoC Network Flow Anomaly Detection Project
# =============================================================================


# -----------------------------------------------------------------------------
# Stage 1: Builder — install Python dependencies and generate Prisma client
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS builder

# Install system dependencies required by libpq and nodejs for Prisma
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libpq-dev \
        curl \
        ca-certificates \
        nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create virtual environment directly in /app/venv so script shebangs remain valid in runtime stage
ENV PATH="/app/venv/bin:$PATH"

COPY requirements.txt .

RUN python -m venv /app/venv && \
    pip install --upgrade pip setuptools wheel && \
    pip install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --no-cache-dir \
        -r requirements.txt

COPY schema.prisma .
RUN prisma generate --schema=schema.prisma


# -----------------------------------------------------------------------------
# Stage 2: Runtime — lean production image
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Install runtime system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder /app/venv /app/venv

# Prepend /app/venv/bin to PATH
ENV PATH="/app/venv/bin:$PATH"

# Copy application source code and artifacts
COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ARTIFACTS_DIR="/app/artifacts" \
    PORT=8000

EXPOSE 8000

USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD /app/venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')"

# Entrypoint using absolute path to venv python executable
CMD ["sh", "-c", "/app/venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
