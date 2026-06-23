# Worker image for strands-temporal.
#
# Build:   docker build -t strands-temporal-worker .
# Run:     docker run --rm --env-file .env strands-temporal-worker
#
# The image installs the package in editable mode and runs the worker
# entrypoint. It expects a Temporal server reachable at TEMPORAL_ADDRESS
# (default localhost:7233 — when running via docker-compose, use
# "temporal:7233" since docker-compose service names resolve on the
# default network).
FROM python:3.12-slim

# ── System dependencies ─────────────────────────────────────────────────────
# - build-essential: needed for some transitive deps' build steps on slim
#   (e.g. cryptography if you ever swap to a Bedrock-native auth path).
# - git: some packages fetch metadata via setuptools_scm.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ───────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies first (better layer caching) ───────────────
# Copy only the metadata files; `pip install` resolves everything.
COPY pyproject.toml ./
COPY strands_temporal ./strands_temporal

# `--no-cache-dir` keeps the image small.
# `pip install .` installs the package and its declared dependencies.
# Editable (-e) would also work but isn't needed in a deployment image.
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir .

# ── Runtime configuration ──────────────────────────────────────────────────
# Sensible defaults; override with `docker run --env` or `--env-file`.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOG_LEVEL=INFO \
    TEMPORAL_ADDRESS=temporal:7233 \
    TEMPORAL_NAMESPACE=default \
    TEMPORAL_TASK_QUEUE=strands-temporal \
    MODEL_PROVIDER=openai_responses

# ── Healthcheck ────────────────────────────────────────────────────────────
# A real readiness probe would query the Temporal frontend. For now,
# just confirm Python can import the entrypoint. Replace with a real
# probe (e.g. `temporal workflow list`) before production deploy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import strands_temporal.run_worker" || exit 1

# ── Entrypoint ─────────────────────────────────────────────────────────────
CMD ["python", "-m", "strands_temporal.run_worker"]
