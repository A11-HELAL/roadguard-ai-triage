# Stage 1: Install lean production dependencies and bake champion model binary
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-prod.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-prod.txt

COPY src/ ./src/
COPY data/RTA_Dataset.csv ./data/RTA_Dataset.csv
RUN /opt/venv/bin/python -m src.model_service

# Stage 2: Minimal non-root runtime image (excludes raw CSV and build artifacts)
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    LOKY_MAX_CPU_COUNT=1

WORKDIR /app

RUN groupadd --system appuser && \
    useradd --system --gid appuser --create-home appuser

COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY models/ui_options.json ./models/ui_options.json
COPY --from=builder /build/models/roadguard_pipeline.joblib ./models/roadguard_pipeline.joblib

RUN chmod -R a+rX /opt/venv && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + (os.environ.get('PORT') or '8000') + '/health', timeout=3)"

CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
