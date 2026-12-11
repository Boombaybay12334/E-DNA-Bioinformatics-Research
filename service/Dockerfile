FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    EDNA_PYTHON=/opt/conda/bin/python \
    EDNA_CORE_DIR=/app/scripts \
    EDNA_MODEL_DIR=/app/models/prod_full_pr2

WORKDIR /app

# Minimal system deps (curl for healthchecks, git for any git-based pip deps)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl git \
    && rm -rf /var/lib/apt/lists/*

COPY service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
RUN pip uninstall -y torchvision

# Copy reusable modules, CLI scripts, and FastAPI service
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY service/app/ /app/app/

# Mount models/prod_full_pr2 at runtime via `-v $(pwd)/models/prod_full_pr2:/app/models/prod_full_pr2:ro`
RUN mkdir -p /app/models/prod_full_pr2

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://127.0.0.1:8001/health || exit 1

CMD ["uvicorn", "app.service:app", "--host", "0.0.0.0", "--port", "8001"]
