# syntax=docker/dockerfile:1
FROM python:3.11-slim

ARG INSTALL_ML=false
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    SUMM_ENVIRONMENT=production \
    SUMM_MODEL_BACKEND=auto

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements.txt \
    && if [ "$INSTALL_ML" = "true" ]; then pip install -r requirements-ml.txt; fi

COPY backend ./backend
COPY frontend ./frontend
COPY configs ./configs
COPY scripts ./scripts
COPY data ./data
COPY docs ./docs
COPY notebooks ./notebooks
COPY pyproject.toml README.md ./

RUN pip install --no-cache-dir -e . && mkdir -p artifacts data/raw

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
