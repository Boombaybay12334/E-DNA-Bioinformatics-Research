# RiNALMo-HierAttn / eDNA Explorer

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![CUDA 12](https://img.shields.io/badge/CUDA-12.x-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![ONNX](https://img.shields.io/badge/ONNX-opset%2017-005ced.svg)](https://onnx.ai/)
[![PR2 v5.0.0](https://img.shields.io/badge/PR2-v5.0.0%20(15%2C502%20genera)-teal.svg)](https://pr2-database.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**RiNALMo-HierAttn** is an open-set, 15,502-class hierarchical taxonomic classifier and out-of-distribution (OOD) "dark taxa" discovery pipeline for eukaryotic 18S rRNA V4 metabarcoding. It pairs a frozen 650M-parameter RNA foundation model (`multimolecule/rinalmo-giga`) with a 4-layer trainable hierarchical attention ensemble (`RiNALMo-HierAttn-Ens3`, 20.2M params/seed) and a non-parametric 1-NN cosine similarity gate in a supervised 512-d hypersphere (`z_genus`), enforcing 100% PR2 tree consistency via constrained 3-head decoding.

> **Note on Provenance:** This repository is a structured, reproducible open-source migration of research originally developed, trained, and validated locally. Large binary checkpoints and HDF5 caches are excluded from Git and fetched via `scripts/download_artifacts.py`.

### Key Highlights
- **100% Extreme Dark-Taxa Catch Rate (`19/19`):** On real-world Tara Oceans 18S V4 data (`fixture_12`, 601 ASVs across 12 samples), flagged all 19/19 ASVs with zero PR2 VSEARCH hits as `Novel`.
- **98.86% Mean VSEARCH Identity on Known ASVs:** `438/438` Known-called Tara Oceans ASVs achieved `98.86%` mean (`99.5%` median) nucleotide identity against PR2.
- **#1 Novelty Detection (`0.783` Flag AUC):** Heterogeneous blending (`RiNALMo-HierAttn-Ens3` + `modelA_reg_ens5`) ranked #1 on `seed100` holdout-genus with the lowest Known Misclassification across all cutoffs (`0.056 / 0.024 / 0.011`) and `0.000` Novel Overcall at $\tau = 0.95$.
- **44s End-to-End Runtime on 8 GB VRAM:** Full 601-ASV Tara Oceans pipeline (feature extraction, 3-seed inference, 46,509-sequence 1-NN search, OOD clustering, and alpha/beta biodiversity analytics) runs in 44 seconds on a single RTX 4060.

---

## 2. Why This Exists (Biological & ML Motivation)

Standard k-mer baselines (`DADA2` Naive Bayes, 6-mer/7-mer MLPs) treat 18S rRNA V4 amplicons as unordered bags of short substrings, discarding long-range RNA secondary structure—including conserved stems, hypervariable E23 helices, pseudoknots, compensatory base changes (CBCs), and length-variable regions (LVRs). Conversely, closed-set softmax classifiers hallucinate confident genus assignments when confronted with uncatalogued marine eukaryotes ("dark taxa").

`RiNALMo-HierAttn` solves both problems in two steps:
1. **Supervised Hyperspherical Metric Learning:** Frozen foundation model embeddings suffer from severe transformer anisotropy (`0.576` raw 1-NN AUC). Projecting token representations through rank-specific `MaskedLightAttention` and L2-normalized `CosineClassifier` heads trained with **FAMO** produces an isotropic 512-d metric space (`z_genus`), lifting 1-NN novelty AUC from `0.576` raw to `0.764` pure (`0.783` blended).
2. **Non-Parametric 1-NN Empty-Space Gate:** At inference, each query's ensemble-averaged `z_genus` vector is compared against 46,509 cached PR2 reference embeddings. The resulting 1-NN cosine similarity $s_q$ gates the genus probability via $\tilde{p}_G = \bar{p}_G \cdot s_q^2$, cleanly suppressing OOD sequences below $\tau = 0.55\text{–}0.60$ without harming in-distribution confidence.

---

## 3. Architecture & 4-Layer Decoupled Pipeline

```text
  Raw 18S V4 RNA/DNA (B, L) ──► [Frozen RiNALMo-giga (33L, 650M, FP16)] ──► Token Embeddings (B, L, 1280)
                                                                                       │
        ┌──────────────────────────────────────────────────────────────────────────────┘
        ▼
  conv_k3: Conv1d(1280→256, k=3, pad=1)    conv_k9: Conv1d(1280→256, k=9, pad=4)
        └──────────────────────────► Concat (B, L, 512) ◄───────────────────────┘
                                            │
                               LayerNorm(512) + GELU + Dropout(0.25) + Mask
                                            │
        ┌───────────────────────────────────┼───────────────────────────────────┐
        ▼                                   ▼                                   ▼
  attn_order (k=9, masked)          attn_family (k=9, masked)           attn_genus (k=5, masked)
        (B, 512)                            (B, 512)                    + Masked Global Max (1024-d)
        │                                   │                                   │
  Tabular (8-d) ─► tab_mlp (8→64) ──────────┼───────────────────────────────────┤
        │                                   ▼                                   ▼
        └────────► proj_order (576→512) ──► proj_family (576→512) ──► proj_genus (1088→512)
                        │                       │                               │
                        ▼                       ▼                   [Hook: z_genus (512-d)]
               CosineClassifier(684)   CosineClassifier(1559)       CosineClassifier(15502)
```

### Parameter Budget (`prod_full_pr2`)

| Module / Stage | Status | Params (1 Seed) | Params (3-Seed Ens3) | Role |
| :--- | :--- | :---: | :---: | :--- |
| `multimolecule/rinalmo-giga` | Frozen (FP16) | ~650,000,000 | ~650,000,000 (shared) | Contextual 33-layer RNA token encoder |
| Multi-Scale 1D-CNN Front-End | Trainable | 3,933,696 | 11,801,088 | Local motif & k-mer compression (`1280 -> 512`) |
| Rank-Specific `MaskedLightAttention` | Trainable | 6,030,848 | 18,092,544 | Masked sequence pooling per rank |
| `tab_mlp` (8 composition stats) | Trainable | 704 | 2,112 | Sequence length, GC/AT skews, 3-part GC, dinuc entropy |
| Hierarchical Projection MLPs | Trainable | 1,151,488 | 3,454,464 | Multimodal fusion & `512-d` `z_genus` space |
| `CosineClassifier` Heads (`684 / 1559 / 15502`) | Trainable | 9,085,443 | 27,256,329 | Hyperspherical classification (capped scale `30.0`) |
| **Total Trainable** | **Trainable** | **20,202,179** | **60,606,537** | Downstream hierarchical classifier |

### 4-Layer Decoupled Pipeline

| Layer | Script | Inputs | Outputs | Compute Profile |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1: Representation** | `scripts/extract_rinalmo_features.py` | `asvs.fasta` | `rinalmo_giga_raw.h5` (FP16) + `v4_tabular_features.tsv` | Heavy GPU (`batch_size=8`, run once) |
| **Layer 2: Inference & OOD Gate** | `scripts/predict_edna.py` | `.h5` + `.tsv` + `prod_full_pr2` | `pred.tsv` + `query_z_genus.pt` (`1536-d` ensemble) | Fast GPU (`batch_size=64`, AMP FP16) |
| **Layer 3: OOD Clustering & Analytics** | `scripts/compute_biodiversity.py` | `pred.tsv` + `query_z_genus.pt` + `counts.tsv` | `taxon_assignments.tsv`, Alpha/Beta matrices, `report_summary.json` | CPU (~2s) |
| **Layer 4: Microservice** | `service/app/service.py` | Multipart FASTA + `counts.tsv` | `/predict` & `/predict-contract` (`Contract v1.0`) | Docker CUDA |

---

## 4. Repository Layout

```text
E-DNA-Bioinformatics-Research/
├── src/rinalmo_hier_attn/         # Reusable model, FAMO, 3-head decoder, 1-NN gate, dataset, I/O
├── scripts/                       # Clean CLI entrypoints (extract, train, predict, biodiversity, ONNX, download)
├── reproduce/                     # Benchmark/ablation scripts (pooling probe, 1-NN ablations, blend, score, Tara dl)
├── results/
│   ├── seed100_holdout_genus/     # Benchmark scoreboard CSV & ablation summary
│   ├── tara_oceans_fixture_12/    # Tara Oceans 601-ASV outputs (alpha, beta, PCoA, report_summary.json)
│   └── live_platform_verification/# Live platform run summary (run-20261206-b46e3a38)
├── service/                       # Portable Dockerized FastAPI ML microservice (excluding binary weights)
├── data/sample/                   # 10-sequence Tara Oceans smoke-test fixture (sample_v4.fasta + sample_counts.tsv)
├── docs/                          # Master technical research report
├── requirements.txt
└── environment.yml
```

---

## 5. Quickstart (5-Minute Smoke Test)

### 1. Install Environment
```bash
conda env create -f environment.yml
conda activate edna-core
# Or via pip:
pip install -r requirements.txt
```

### 2. Download Production Artifacts (`prod_full_pr2`)
```bash
python scripts/download_artifacts.py --out-dir models/prod_full_pr2
```

### 3. Run End-to-End Inference on the 10-Sequence Sample
```bash
# Layer 1: Extract RiNALMo-giga FP16 embeddings & 8 tabular features
python scripts/extract_rinalmo_features.py \
  --fasta data/sample/sample_v4.fasta \
  --out-dir out/sample

# Layer 2: 3-seed ensemble inference + 1-NN cosine gate
python scripts/predict_edna.py \
  --fasta data/sample/sample_v4.fasta \
  --h5 out/sample/rinalmo_giga_raw.h5 \
  --tab out/sample/v4_tabular_features.tsv \
  --ref-tax models/prod_full_pr2/ref.tax.tsv \
  --ckpts models/prod_full_pr2/ckpt_rinalmo_prod_s42.pt \
          models/prod_full_pr2/ckpt_rinalmo_prod_s43.pt \
          models/prod_full_pr2/ckpt_rinalmo_prod_s44.pt \
  --ref-caches models/prod_full_pr2/ref_z_genus_prod_s42.pt \
               models/prod_full_pr2/ref_z_genus_prod_s43.pt \
               models/prod_full_pr2/ref_z_genus_prod_s44.pt \
  --knn-power 2.0 \
  --out-pred out/sample/pred.tsv \
  --out-emb out/sample/query_z_genus.pt

# Layer 3: Dark-taxa clustering & alpha/beta biodiversity analytics
python scripts/compute_biodiversity.py \
  --pred out/sample/pred.tsv \
  --emb out/sample/query_z_genus.pt \
  --counts data/sample/sample_counts.tsv \
  --tau 0.55 \
  --cluster-dist 0.18 \
  --out-dir out/sample/biodiversity
```

**Expected Outputs** in `out/sample/biodiversity/`:
- `taxon_assignments.tsv` (Known genera + `Parent__NovelGen_###` dark-taxa clusters)
- `alpha_diversity.tsv` (Hill $^0D/^1D/^2D$, Chao–Jost coverage, Pielou $J$, Embedding-MPD/MNTD)
- `beta_bray_curtis.tsv`, `beta_aitchison.tsv`, `beta_jaccard_{total,turnover,nestedness}.tsv`, `beta_embedding_energy.tsv`, `pcoa_aitchison.tsv`
- `report_summary.json`

---

## 6. ONNX Export & Docker Microservice

### Export Downstream Head to ONNX
> **Note:** `export_onnx.py` exports the lightweight 4-layer `RiNALMoHierAttn` downstream head (20.2M params) with dynamic `batch_size` and `seq_len` axes, decoupled from the frozen 650M `RiNALMo-giga` backbone.

```bash
python scripts/export_onnx.py \
  --ckpt models/prod_full_pr2/ckpt_rinalmo_prod_s42.pt \
  --out-onnx models/prod_full_pr2/rinalmo_hier_attn_s42.onnx
```
This automatically validates the graph with `onnx.checker` and verifies numerical parity against PyTorch via `onnxruntime`.

### Dockerized FastAPI Microservice (`service/`)
Build from the repository root and mount `models/prod_full_pr2/` read-only:
```bash
docker build -f service/Dockerfile -t edna-ml-service:latest .
docker run --rm --gpus all -p 8001:8001 \
  -v "$(pwd)/models/prod_full_pr2:/app/models/prod_full_pr2:ro" \
  edna-ml-service:latest
```
- `GET /health` — CUDA & model bundle readiness check.
- `POST /predict` — Full ML + biodiversity JSON bundle.
- `POST /predict-contract` — Strict eDNA Explorer `Contract v1.0` payload (`taxonomy_tree`, `sequences`, `extras.embedding_2d`).

---

## 7. Key Results & Ablations

### Table 1 — Zero-Shot Pooling Probe (`seed100`, 14,311 Genera)
Benchmarked via `reproduce/analyze_embeddings.py` on `seed100` (`34,457` ref / `5,740` query) using cosine similarity to L2-normalized genus centroids:

| Pooled View | Dimensions | Known Genus Acc (14,311-way) | Known-vs-Novel AUROC |
| :--- | :---: | :---: | :---: |
| **`max`** | **1,280** | **`0.6809`** | **`0.6734`** |
| `mean + max` | 2,560 | `0.6568` | `0.6598` |
| `3-seg mean` (5' / Mid / 3') | 3,840 | `0.5166` | `0.5972` |
| `mean` | 1,280 | `0.4647` | `0.5897` |
| `8 tabular only` | 8 | `0.1562` | `0.5154` |

### Table 2 — `seed100` Holdout-Genus Scoreboard
Full CSV and analysis in [results/seed100_holdout_genus/](file:///home/abhinav/Desktop/E-DNA-Bioinformatics-Research/results/seed100_holdout_genus/SUMMARY.md):

| Model | flag AUC | Known Exact (`@0.5 / @0.8 / @0.95`) | Known Misclass (`@0.5 / @0.8 / @0.95`) | Novel Exact (`@0.5 / @0.8 / @0.95`) | Novel Overcall (`@0.5 / @0.8 / @0.95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`blend_rinalmo_ens3_p2_modelA_ens5`** | **`0.783`** | `0.505 / 0.251 / 0.014` | **`0.056 / 0.024 / 0.011`** | `0.634 / 0.652 / 0.535` | `0.123 /` **`0.024 / 0.000`** |
| **`modelA_reg_ens5`** *(5-model baseline)* | `0.781` | `0.487 / 0.256 / 0.047` | `0.068 / 0.026 / 0.012` | **`0.666 / 0.662`** `/ 0.505` | **`0.120`** `/ 0.028 / 0.004` |
| **`rinalmo_v2_ens3_knn_p2.0`** *(pure RiNALMo)* | `0.764` | `0.526 / 0.279 / 0.041` | `0.098 / 0.043 / 0.023` | `0.596 / 0.660 /` **`0.606`** | `0.190 / 0.040 / 0.002` |
| **`nb_k7`** *(Naive Bayes baseline)* | `0.748` | **`0.733 / 0.636 / 0.536`** | `0.159 / 0.084 / 0.049` | `0.235 / 0.422 / 0.481` | `0.618 / 0.335 / 0.194` |
| **`rinalmo_hier_attn`** *(Run 1 Kendall)* | `0.730` | `0.624 / 0.528 / 0.413` | `0.181 / 0.084 / 0.033` | `0.188 / 0.175 / 0.084` | `0.495 / 0.255 / 0.115` |

**Key Ablations:**
- **FAMO vs. Kendall Weighting:** Kendall weighting misread Genus's high initial CE ($\ln(14311) \approx 9.57$) as noise and suppressed Genus weight to `0.18`. Replacing it with FAMO lifted Val O/F/G from `0.9450 / 0.9055 / 0.5338` to `0.9463 / 0.9061 / 0.5554`.
- **3-Head PR2 Decoding vs. Bottom-Up Marginalization:** Top-down decoding across `head_order`, `head_family`, and `head_genus` jumped `@0.8` Novel Exact from `0.175` to `0.504` before 1-NN gating.
- **Supervised `z_genus` 1-NN vs. Raw `1280-d` 1-NN:** Raw `1280-d` max-pooled 1-NN scored `0.576` AUC due to transformer anisotropy, whereas supervised `512-d` `z_genus` 1-NN reached `0.764` (`ens3`, `p=2.0`).

### Table 3 — Real-World Tara Oceans 18S V4 Validation (`fixture_12`, 601 ASVs, 12 Samples)
Full outputs in [results/tara_oceans_fixture_12/](file:///home/abhinav/Desktop/E-DNA-Bioinformatics-Research/results/tara_oceans_fixture_12/SUMMARY.md):

| Model Status ($\tau=0.55$) | Count (with VSEARCH hit) | Mean Identity | Median Identity | Min Identity | Max Identity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Known** | `438 / 438` | **`98.86%`** | **`99.5%`** | `90.7%` | `100.0%` |
| **Novel** | `144 / 163` *(+19/19 zero-hit)* | **`94.63%`** | **`95.5%`** | `81.2%` | `100.0%` |

Agreement against published Tara Oceans baselines on our **438 Known ASVs** (and All 601 ASVs):
- **`pr2_dada2_taxonomy`:** `89.8%` Order / `88.6%` Family / `66.1%` Genus (`85.3% / 83.8% / 61.4%` all)
- **`pr2_vsearch_taxonomy`:** `87.1%` Order / `84.3%` Family / `56.2%` Genus (`81.1% / 77.3% / 47.7%` all)
- **`pr2_idtaxa_taxonomy`:** `78.5%` Order / `78.5%` Family / `60.3%` Genus (`74.3% / 75.8% / 58.7%` all)

### Live Platform Verification Summary
Verified end-to-end on [`https://e-dna-sigma.vercel.app/`](https://e-dna-sigma.vercel.app/) (see [results/live_platform_verification/](file:///home/abhinav/Desktop/E-DNA-Bioinformatics-Research/results/live_platform_verification/SUMMARY.md)):
- **Run ID:** `run-20261206-b46e3a38` (`100` ASVs, `5` Tara Oceans samples, `1,539,673` total reads, $\tau = 0.60$).
- **Resolution & Diversity:** `76%` genus-resolved (`8/8`), `24%` intermediate rank, `0%` unassigned/QC-rejected; **Mean Shannon** `2.910`, **Mean Simpson** `0.906`, **Mean Novel Read Share** `21.6%`.

---

## 8. Reproducing Full Training & Benchmarks

1. **Download Datasets:**
   - Download **PR2 v5.0.0** (`pr2_version_5.0.0_SSU_taxo_long.fasta.gz`) from [pr2-database.org](https://pr2-database.org/) and extract 18S V4 amplicons (`46,509` deduplicated sequences).
   - Download **Tara Oceans 18S V4** (Zenodo `17431325`):
     ```bash
     bash reproduce/download_tara_oceans.sh data/tara_oceans
     ```
2. **Extract RiNALMo-giga Embeddings (~38 min on 8 GB RTX 4060, 46 GB FP16 HDF5):**
   ```bash
   python scripts/extract_rinalmo_features.py --fasta data/pr2/pr2_v4.fasta --out-dir work/features --batch-size 8
   ```
3. **Train 3-Seed Ensemble (~82 min/seed on RTX 4060 for `seed100`; ~5h 38m total for full PR2):**
   ```bash
   for s in 42 43 44; do
     python scripts/train_rinalmo_hier_attn.py \
       --h5 work/features/rinalmo_giga_raw.h5 \
       --tab work/features/v4_tabular_features.tsv \
       --split-dir work/splits_dev/holdout_genus/seed100 \
       --ckpt work/splits_dev/holdout_genus/seed100/ckpt_s${s}.pt \
       --out-pred work/splits_dev/holdout_genus/seed100/pred_s${s}.tsv \
       --epochs 35 --batch-size 32 --grad-accum 2 --seed ${s}
   done
   ```
4. **Evaluate 1-NN Gate & Score Benchmark:**
   ```bash
   python reproduce/eval_rinalmo_ens_knn.py \
     --h5 work/features/rinalmo_giga_raw.h5 \
     --tab work/features/v4_tabular_features.tsv \
     --split-dir work/splits_dev/holdout_genus/seed100 \
     --ckpts work/splits_dev/holdout_genus/seed100/ckpt_s{42,43,44}.pt \
     --knn-powers 2.0
   python reproduce/score.py --split-dir work/splits_dev/holdout_genus/seed100
   ```

---

## 9. Documentation, Citation & License

- **Full Technical Report:** [docs/edna_explorer_master_technical_research_report.md](file:///home/abhinav/Desktop/E-DNA-Bioinformatics-Research/docs/edna_explorer_master_technical_research_report.md)
- **Benchmark & Validation Results:** [results/](file:///home/abhinav/Desktop/E-DNA-Bioinformatics-Research/results/)

### Citation
```bibtex
@software{rinalmo_hier_attn_edna_2026,
  title   = {RiNALMo-HierAttn / eDNA Explorer: Open-Set Hierarchical 18S rRNA Taxonomic Classification and Dark-Taxa Discovery},
  author  = {Abhinav},
  year    = {2026},
  url     = {https://github.com/abhinav/E-DNA-Bioinformatics-Research}
}
```

### References
- **PR2 v5.0.0:** Guillou et al., *Nucleic Acids Research* (2013) / [pr2-database.org](https://pr2-database.org/)
- **Tara Oceans 18S V4:** `nf-core/ampliseq 2.13` benchmark dataset, [Zenodo 17431325](https://zenodo.org/records/17431325)
- **RiNALMo:** Penić et al., *RiNALMo: General-Purpose RNA Language Models Can Generalize Well on Structure Prediction Tasks* (2024)
- **Light Attention:** Stärk et al., *Light Attention Predicts Protein Location from the Language of Life*, *Bioinformatics Advances* (2021)
- **FAMO:** Liu et al., *FAMO: Fast Adaptive Multitask Optimization*, *NeurIPS* (2023)

Released under the **MIT License**.
