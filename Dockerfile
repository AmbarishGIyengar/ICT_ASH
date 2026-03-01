# ICT Engine v2 — Production Dockerfile
# Multi-stage build for minimal image size

# ─── Stage 1: Build ──────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies into a prefix dir
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ─── Stage 2: Runtime ─────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Security: non-root user
RUN useradd -m -u 1000 ictengine
WORKDIR /app

# Copy installed packages
COPY --from=builder /install /usr/local

# Copy application code
COPY --chown=ictengine:ictengine . .

# Create required directories
RUN mkdir -p logs data && chown -R ictengine:ictengine logs data

# Switch to non-root
USER ictengine

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
    || exit 1

# Expose API port
EXPOSE 8000

# Labels
LABEL org.opencontainers.image.title="ICT Engine v2"
LABEL org.opencontainers.image.description="Institutional ICT Market Intelligence Agent"
LABEL org.opencontainers.image.version="2.0.0"

# Environment defaults (override via docker run -e or docker-compose)
ENV ICT_MOCK_MODE=false
ENV LOG_LEVEL=INFO
ENV LOG_JSON=true
ENV ICT_API_HOST=0.0.0.0
ENV ICT_API_PORT=8000

# Start API + runner concurrently
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--access-log", \
     "--log-level", "info"]
