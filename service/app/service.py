#!/usr/bin/env python3
"""
Portable eDNA ML Microservice (Port 8001).
Endpoints:
  GET  /health            -> Service & GPU readiness check
  POST /predict           -> Full ML + SOTA Biodiversity JSON bundle
  POST /predict-contract  -> Strict eDNA Explorer Contract v1.0 JSON payload
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent.parent
_default_core = BASE_DIR / "core" if (BASE_DIR / "core").exists() else BASE_DIR.parent / "scripts"
CORE_DIR = Path(os.environ.get("EDNA_CORE_DIR", str(_default_core)))

def _load_embedding_2d_map(emb_path) -> dict[str, dict[str, float]]:
    """Project (N, D) z_genus embeddings from query_z_genus.pt to 2D via SVD/PCA."""
    import numpy as np
    import torch

    emb_path = Path(emb_path)
    if not emb_path.exists():
        return {}
    data = torch.load(emb_path, map_location="cpu", weights_only=False)
    ids = [str(x) for x in data.get("ids", [])]
    z = data.get("z_genus")
    if z is None or len(ids) == 0:
        return {}

    z_np = np.asarray(z.float().numpy(), dtype=np.float64)
    n = z_np.shape[0]
    if n == 1:
        return {ids[0]: {"x": 0.0, "y": 0.0}}

    z_centered = z_np - z_np.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(z_centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((n, 1))])

    out = {}
    for i, sid in enumerate(ids):
        x, y = float(coords[i, 0]), float(coords[i, 1])
        if np.isfinite(x) and np.isfinite(y):
            out[sid] = {"x": round(x, 5), "y": round(y, 5)}
    return out

MODEL_DIR = Path(os.environ.get("EDNA_MODEL_DIR", str(BASE_DIR / "models" / "prod_full_pr2")))
PYTHON_BIN = os.environ.get("EDNA_PYTHON", sys.executable)

CKPTS = [
    str(MODEL_DIR / "ckpt_rinalmo_prod_s42.pt"),
    str(MODEL_DIR / "ckpt_rinalmo_prod_s43.pt"),
    str(MODEL_DIR / "ckpt_rinalmo_prod_s44.pt"),
]
REF_CACHES = [
    str(MODEL_DIR / "ref_z_genus_prod_s42.pt"),
    str(MODEL_DIR / "ref_z_genus_prod_s43.pt"),
    str(MODEL_DIR / "ref_z_genus_prod_s44.pt"),
]
REF_TAX = str(MODEL_DIR / "ref.tax.tsv")

RANKS_UPPER = [
    "Domain", "Supergroup", "Division", "Subdivision",
    "Class", "Order", "Family", "Genus",
]
RANKS_LOWER = [r.lower() for r in RANKS_UPPER]

GPU_LOCK = threading.Lock()

app = FastAPI(title="eDNA ML Classification & Biodiversity Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _run_cmd(cmd: list[str], step_name: str):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail=f"{step_name} failed:\n{proc.stderr[-1500:]}",
        )


def _parse_fasta_lengths(fasta_path: Path) -> dict[str, int]:
    lengths: dict[str, int] = {}
    cur_id = None
    cur_len = 0
    with open(fasta_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    lengths[cur_id] = cur_len
                cur_id = line[1:].split()[0].split(";")[0]
                cur_len = 0
            else:
                cur_len += len(line)
        if cur_id is not None:
            lengths[cur_id] = cur_len
    return lengths


def _run_pipeline(
    fasta_bytes: bytes,
    counts_bytes: Optional[bytes],
    tau: float,
    knn_power: float,
    cluster_dist: float,
    batch_size: int,
):
    tmp_dir = Path(tempfile.mkdtemp(prefix="edna_job_"))
    try:
        fasta_path = tmp_dir / "input.fasta"
        fasta_path.write_bytes(fasta_bytes)
        seq_lengths = _parse_fasta_lengths(fasta_path)

        counts_path = None
        if counts_bytes is not None:
            counts_path = tmp_dir / "counts.tsv"
            counts_path.write_bytes(counts_bytes)

        emb_dir = tmp_dir / "emb"
        out_dir = tmp_dir / "out"
        emb_dir.mkdir()
        out_dir.mkdir()

        with GPU_LOCK:
            _run_cmd(
                [
                    PYTHON_BIN, str(CORE_DIR / "extract_rinalmo_features.py"),
                    "--fasta", str(fasta_path),
                    "--out-dir", str(emb_dir),
                    "--batch-size", str(batch_size),
                ],
                "extract_rinalmo_features",
            )
            _run_cmd(
                [
                    PYTHON_BIN, str(CORE_DIR / "predict_edna.py"),
                    "--fasta", str(fasta_path),
                    "--h5", str(emb_dir / "rinalmo_giga_raw.h5"),
                    "--tab", str(emb_dir / "v4_tabular_features.tsv"),
                    "--ref-tax", REF_TAX,
                    "--ckpts", *CKPTS,
                    "--ref-caches", *REF_CACHES,
                    "--knn-power", str(knn_power),
                    "--out-pred", str(out_dir / "pred.tsv"),
                    "--out-emb", str(out_dir / "query_z_genus.pt"),
                ],
                "predict_edna",
            )

        bio_cmd = [
            PYTHON_BIN, str(CORE_DIR / "compute_biodiversity.py"),
            "--pred", str(out_dir / "pred.tsv"),
            "--emb", str(out_dir / "query_z_genus.pt"),
            "--tau", str(tau),
            "--cluster-dist", str(cluster_dist),
            "--out-dir", str(out_dir),
        ]
        if counts_path is not None:
            bio_cmd += ["--counts", str(counts_path)]
        _run_cmd(bio_cmd, "compute_biodiversity")

        df_pred = pd.read_csv(out_dir / "pred.tsv", sep="\t")
        df_assign = pd.read_csv(out_dir / "taxon_assignments.tsv", sep="\t")
        summary = json.loads((out_dir / "report_summary.json").read_text())
        emb_2d_map = _load_embedding_2d_map(out_dir / "query_z_genus.pt")
        return df_pred, df_assign, summary, seq_lengths, emb_2d_map
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _build_contract_v1(
    df_pred: pd.DataFrame,
    df_assign: pd.DataFrame,
    seq_lengths: dict[str, int],
    run_id: str,
    tau: float,
    knn_power: float,

    emb_2d_map: Optional[dict] = None,
) -> dict:
    assign_map = {str(r["id"]): r for _, r in df_assign.iterrows()}
    emb_2d_map = emb_2d_map or {}
    sequences = []
    status_counts = Counter()
    depth_rank_counts = Counter()

    for _, row in df_pred.iterrows():
        sid = str(row["id"])
        seq_len = seq_lengths.get(sid)
        lineage = []
        assigned_depth = 0
        deepest_rank = None
        deepest_taxon = None
        prefix_open = True

        for r_up, r_low in zip(RANKS_UPPER, RANKS_LOWER):
            raw_tax = row.get(r_up)
            taxon = None if pd.isna(raw_tax) or str(raw_tax).strip() == "" else str(raw_tax).strip()
            raw_conf = row.get(f"{r_up}_conf")
            conf = None if pd.isna(raw_conf) else round(float(raw_conf), 4)

            if prefix_open and taxon is not None and conf is not None and conf >= tau:
                is_assigned = True
                assigned_depth += 1
                deepest_rank = r_low
                deepest_taxon = taxon
            else:
                is_assigned = False
                prefix_open = False

            lineage.append({
                "rank": r_low,
                "taxon": taxon,
                "confidence": conf,
                "assigned": is_assigned,
            })

        if assigned_depth == len(RANKS_LOWER):
            status = "assigned_full"
        elif assigned_depth > 0:
            status = "assigned_partial"
        else:
            status = "unassigned"

        status_counts[status] += 1
        depth_rank_counts[deepest_rank if deepest_rank is not None else "none"] += 1

        warnings = []
        if seq_len is not None and seq_len < 200:
            warnings.append("length_below_200")
        elif seq_len is not None and seq_len > 2000:
            warnings.append("length_above_2000")

        a_row = assign_map.get(sid, {})
        ksim = round(float(row["knn_1nn_sim"]), 4) if "knn_1nn_sim" in row and not pd.isna(row["knn_1nn_sim"]) else None
        g_conf = float(row["Genus_conf"]) if not pd.isna(row["Genus_conf"]) else 0.0

        sequences.append({
            "id": sid,
            "length": seq_len,
            "status": status,
            "assigned_depth": assigned_depth,
            "deepest_rank": deepest_rank,
            "deepest_taxon": deepest_taxon,
            "lineage": lineage,
            "warnings": warnings,
            "extras": {
                "novelty": {
                    "score": round(1.0 - g_conf, 4),
                    "method": f"z_genus_1nn_cosine_gate_p{knn_power}",
                    "knn_1nn_similarity": ksim,
                    "putative_novel_genus": str(a_row["final_taxon"]) if a_row.get("status") == "Novel" else None,
                },
                "embedding_2d": emb_2d_map.get(sid)
            },
        })

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "contract_version": "1.0",
        "run": {
            "run_id": run_id,
            "created_utc": now_utc,
            "model": {
                "name": "RiNALMo-HierAttn-Ens3",
                "version": "prod_full_pr2_v1.0",
                "code_commit": None,
            },
            "reference": {
                "name": "PR2",
                "version": "5.0.0",
                "subset": "18S V4, deduplicated (46,509 seqs, 15,502 genera)",
            },
            "marker": {
                "gene": "18S rRNA",
                "region": "V4",
            },
            "ranks": RANKS_LOWER,
            "threshold": {
                "tau": tau,
                "rule": "assigned_depth = number of leading ranks (from the root) whose confidence >= tau",
            },
            "confidence_semantics": (
                f"3-seed RiNALMo-HierAttn ensemble softmax probability gated by "
                f"1-NN cosine similarity^{knn_power} in 512-d z_genus hypersphere"
            ),
        },
        "sequences": sequences,
        "summary": {
            "n_sequences": len(sequences),
            "n_by_status": dict(status_counts),
            "n_by_deepest_rank": dict(depth_rank_counts),
        },
    }


@app.get("/health")
def health():
    missing = [p for p in CKPTS + REF_CACHES + [REF_TAX] if not os.path.exists(p)]
    return {
        "status": "ok" if not missing else "degraded",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_bundle": "prod_full_pr2_ens3",
        "missing_artifacts": missing,
    }


@app.post("/predict-contract")
async def predict_contract(
    fasta: UploadFile = File(..., description="Input 18S V4 FASTA file"),
    run_id: Optional[str] = Form(None, description="Run ID from eDNA Explorer backend"),
    tau: float = Form(0.55),
    knn_power: float = Form(2.0),
    cluster_dist: float = Form(0.18),
    batch_size: int = Form(8),
):
    rid = run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}"
    df_pred, df_assign, _summary, seq_lengths, emb_2d_map = _run_pipeline(
        await fasta.read(), None, tau, knn_power, cluster_dist, batch_size
    )
    return _build_contract_v1(df_pred, df_assign, seq_lengths, rid, tau, knn_power, emb_2d_map=emb_2d_map)


@app.post("/predict")
async def predict(
    fasta: UploadFile = File(..., description="Input 18S V4 FASTA file"),
    counts: Optional[UploadFile] = File(None, description="Optional ASV x Sample counts TSV"),
    tau: float = Form(0.55),
    knn_power: float = Form(2.0),
    cluster_dist: float = Form(0.18),
    batch_size: int = Form(8),
):
    counts_bytes = await counts.read() if counts is not None else None
    df_pred, df_assign, summary, _seq_lengths, _emb_2d_map = _run_pipeline(
        await fasta.read(), counts_bytes, tau, knn_power, cluster_dist, batch_size
    )
    return {
        "model_name": "RiNALMo-HierAttn-Ens3",
        "model_version": "prod_full_pr2_v1.0",
        "parameters": {"tau": tau, "knn_power": knn_power, "cluster_dist": cluster_dist},
        "biodiversity_summary": summary,
        "assignments": df_assign.to_dict(orient="records"),
        "raw_predictions": df_pred.to_dict(orient="records"),
    }
