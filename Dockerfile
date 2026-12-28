# Builder stage
FROM python:3.12-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip
RUN pip install uv

COPY pyproject.toml uv.lock /app/

uv venv --python /usr/local/bin/python3/

RUN uv sync --locked --no-dev --no-install-project

# Runtime stage
FROM python:3.12-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN groupadd -g 1000 appuser && useradd -r -u 1000 -g appuser appuser
RUN mkdir -p /app/data && chown -R 1000:1000 /app/data

COPY --from=builder --chown=1000:1000 /app/.venv /app/.venv

# Preserve full package structure for imports
COPY --chown=1000:1000 src /app/src
COPY --chown=1000:1000 artifacts /app/artifacts

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/app/artifacts/model_v1.joblib \
    DATABASE_URL=sqlite+aiosqlite:////app/data/predictions.db \
    PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
 CMD python3 -c "import urllib.request; resp=urllib.request.urlopen('http://localhost:8000/health'); exit(0 if resp.status==200 else 1)"

EXPOSE 8000

CMD ["uvicorn", "predictive_maintenance.api.routes:app", "--host", "0.0.0.0", "--port", "8000"]

