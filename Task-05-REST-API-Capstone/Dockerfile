# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH="/app:/app/Task-05-REST-API-Capstone" \
    EDURISK_CHAMPION_MODEL_PATH="/app/Task-03-Supervised-Modeling/artifacts/champion_model_pipeline.joblib" \
    EDURISK_MODELING_SUMMARY_PATH="/app/Task-03-Supervised-Modeling/reports/modeling_summary.json"

WORKDIR /app

# Create non-root runtime user
RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid appuser --shell /bin/bash --create-home appuser

# Install lean pinned API dependencies
COPY Task-05-REST-API-Capstone/requirements-api.txt /app/requirements-api.txt
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements-api.txt

# Copy minimal runtime package files (no raw data, no notebooks, no dev/test caches)
COPY src/__init__.py /app/src/__init__.py
COPY Task-02-Feature-Engineering/src/__init__.py /app/Task-02-Feature-Engineering/src/__init__.py
COPY Task-02-Feature-Engineering/src/preprocessing.py /app/Task-02-Feature-Engineering/src/preprocessing.py
COPY Task-03-Supervised-Modeling/artifacts/ /app/Task-03-Supervised-Modeling/artifacts/
COPY Task-03-Supervised-Modeling/reports/ /app/Task-03-Supervised-Modeling/reports/
COPY Task-05-REST-API-Capstone/ /app/Task-05-REST-API-Capstone/

RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0 if r.status == 200 else 1)"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
