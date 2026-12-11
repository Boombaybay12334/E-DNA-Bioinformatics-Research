# eDNA ML Microservice (FastAPI + CUDA)

Portable GPU-accelerated inference service exposing `RiNALMo-HierAttn-Ens3` and the 1-NN cosine similarity gate on port `8001`.

## Endpoints
- `GET /health` — Service, CUDA, and model-bundle readiness check.
- `POST /predict` — Full ML + biodiversity JSON bundle (`report_summary.json`, `taxon_assignments.tsv`, alpha/beta diversity).
- `POST /predict-contract` — Strict eDNA Explorer `Contract v1.0` JSON payload (`taxonomy_tree`, `sequences`, `extras.embedding_2d`).

## Build & Run (Mounting `models/prod_full_pr2/`)

First download the production model bundle into `models/prod_full_pr2/`:
```bash
python scripts/download_artifacts.py --out-dir models/prod_full_pr2
```

Build the Docker image from the **repository root**:
```bash
docker build -f service/Dockerfile -t edna-ml-service:latest .
```

Run with NVIDIA GPU access and mount `models/prod_full_pr2/` read-only:
```bash
docker run --rm --gpus all -p 8001:8001 \
  -v "$(pwd)/models/prod_full_pr2:/app/models/prod_full_pr2:ro" \
  edna-ml-service:latest
```

Verify readiness:
```bash
curl http://127.0.0.1:8001/health
```
