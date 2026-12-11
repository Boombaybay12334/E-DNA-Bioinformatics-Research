# eDNA Explorer: Deep-Learning 18S rRNA V4 Taxonomic Classification, Out-of-Distribution Novelty Discovery & Ecological Biodiversity Platform

**Master Technical, Research, and Engineering Report**  
**Date:** December 6, 2026  
**Live Platform:** `https://e-dna-sigma.vercel.app/`  
**Production Model Bundle:** `RiNALMo-HierAttn-Ens3` (`prod_full_pr2_v1.0`)  
**Reference Database:** PR2 v5.0.0 (18S rRNA V4, deduplicated: $46{,}509$ sequences, $15{,}502$ genera)  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Biological Foundation: 18S rRNA V4 Structural & Evolutionary Genomics](#2-biological-foundation-18s-rrna-v4-structural--evolutionary-genomics)
3. [Representation Learning: Why RNA-BERT (`RiNALMo-giga`) + Tabular Features](#3-representation-learning-why-rna-bert-rinalmo-giga--tabular-features)
4. [Feature Extraction & Zero-Shot Embedding Probing](#4-feature-extraction--zero-shot-embedding-probing)
5. [Neural Architecture: `RiNALMo-HierAttn` (Per-Seed & Ensemble)](#5-neural-architecture-rinalmo-hierattn-per-seed--ensemble)
6. [Iterative Engineering Log & Benchmark Scoreboard (`seed100`)](#6-iterative-engineering-log--benchmark-scoreboard-seed100)
7. [Production Model Bundle (`prod_full_pr2`) & 4-Layer ML Pipeline](#7-production-model-bundle-prod_full_pr2--4-layer-ml-pipeline)
8. [Real-World Ecological Validation: Tara Oceans 18S V4 (`fixture_12`)](#8-real-world-ecological-validation-tara-oceans-18s-v4-fixture_12)
9. [Full-Stack Web Platform Architecture (`eDNA Explorer`)](#9-full-stack-web-platform-architecture-edna-explorer)
10. [Ecological, Biodiversity & Latent Space Mathematics](#10-ecological-biodiversity--latent-space-mathematics)
11. [Interactive Visualization Suite (Pack A, Pack B & ML Embedding Map)](#11-interactive-visualization-suite-pack-a-pack-b--ml-embedding-map)
12. [Live Production Verification Results (`run-20261206-b46e3a38`)](#12-live-production-verification-results-run-20261206-b46e3a38)
13. [Key Architectural Decisions & Engineering Lessons Learned](#13-key-architectural-decisions--engineering-lessons-learned)
14. [References & Data Provenance](#14-references--data-provenance)

---

## 1. Executive Summary

**eDNA Explorer** is an end-to-end marine environmental DNA (eDNA) metabarcoding intelligence platform engineered to solve one of the hardest open problems in computational biodiversity: **15,502-class hierarchical taxonomic classification and out-of-distribution (OOD) "dark taxa" discovery** from short (~380–420 bp) eukaryotic 18S rRNA V4 amplicon sequences.

Traditional k-mer and alignment-based classifiers (e.g., Naive Bayes, VSEARCH, DADA2) suffer from two structural failure modes in under-sampled marine environments:
1. **Loss of RNA Secondary Structure:** Bag-of-k-mer representations erase amplicon length, motif position, and long-range stem pairings; a single point mutation in a novel genus breaks $k$ consecutive k-mers simultaneously.
2. **Overconfident Hallucination or Information Loss on Novel Taxa:** Standard classifiers either force unknown deep-sea organisms into false named genera or collapse them into an uninformative `"Unassigned"` bucket.

To overcome these limitations, eDNA Explorer pairs a **650M-parameter frozen RNA Foundation Model (`multimolecule/rinalmo-giga`)** with a custom **3-seed Hierarchical Attention Ensemble (`RiNALMo-HierAttn-Ens3`, $60.6\text{M}$ trainable parameters)**, a **non-parametric 1-NN cosine similarity gate** in a supervised $512$-dimensional hypersphere (`z_genus`), and a **decoupled full-stack web platform** (Vercel + FastAPI + Supabase + Docker CUDA).

### Headline Achievements
* **100% Catch Rate on Extreme Dark Taxa:** On a real-world Tara Oceans 18S V4 test fixture ($601$ ASVs across $12$ ocean samples), `RiNALMo-HierAttn-Ens3` flagged **19 out of 19 ($100\%$)** extreme novel sequences that returned zero PR2 hits under VSEARCH, while achieving **$98.86\%$ mean identity** ($99.5\%$ median) on sequences called Known.
* **Strong Hierarchical Agreement:** Against published Tara Oceans `PR2-DADA2` baselines, Known predictions achieved **$89.8\%$ Order**, **$88.6\%$ Family**, and **$66.1\%$ Genus** exact match across a $15{,}502$-class fine-grained space.
* **SOTA Benchmark Performance (`seed100` Holdout-Genus):** Heterogeneous blending (`RiNALMo-HierAttn-Ens3` + `modelA_reg_ens5`) achieved **#1 overall novelty detection (`0.783` flag AUC)** with the lowest Known Misclassification across all cutoffs (`0.056 / 0.024 / 0.011`) and `0.000` Novel Overcall at $\tau = 0.95$.
* **Production Speed & Live Deployment:** Full GPU feature extraction, 3-seed ensemble inference, 46,509-vector similarity search, OOD clustering, and biodiversity computation run in **44 seconds** on a single RTX 4060 (8 GB VRAM). The complete platform is deployed live on Vercel backed by Dockerized FastAPI/CUDA services and Supabase PostgreSQL, featuring real-time $\tau$ re-thresholding, Hurlbert analytical rarefaction, interactive taxonomy trees/sunbursts/Sankeys, and a **2D RiNALMo Latent Embedding Space Map**.

---

## 2. Biological Foundation: 18S rRNA V4 Structural & Evolutionary Genomics

### 2.1 Why 18S rRNA V4 Is Not a Plain Text String
The eukaryotic 18S rRNA gene is a **folded, non-coding structural RNA** forming the small subunit (SSU) of the eukaryotic ribosome. Functional constraints inside the ribosome impose massive site-to-site variation in evolutionary rates. In standard metabarcoding (e.g., Hadziavdic et al., 2014, *PLoS ONE*; Guillou et al., 2013; Vaulot et al., 2021; Ribosomal Operon Database, 2024, `PMC11646303`), the **V4 hypervariable region** (~380–420 bp, amplified via universal primers `TAReuk454FWD1` and `TAReukREV3`) is the primary eukaryotic metabarcode because it is unique to eukaryotes, absent in bacteria, and spans the longest multi-helix expansion domain (**Helices E23-1 through E23-14**).

### 2.2 The 7 Structural & Compositional Signals Inside an Intact 18S V4 Strand
Because environmental laboratories output raw `A, C, G, T` Amplicon Sequence Variants (ASVs) after paired-end merging, primer trimming, and denoising, any deep learning model must infer structural biology directly from sequence text. Evolutionary pressure carves V4 into seven distinct taxonomic signals:

| Taxonomic Rank | Primary Discriminating Features Inside an Intact 18S V4 Strand |
| :--- | :--- |
| **Domain / Supergroup / Division** | Anchored stem pairings (`E23-2`), two long-range tertiary pseudoknots (`E23-9..12` and `E23-13/14`), presence/absence of major helices, clade-level GC mutational bias (e.g., high GC in Haptophyta). |
| **Class / Order** | Presence/absence of specific sub-helices as molecular apomorphies (e.g., bifurcated `E23-2..5` in pterygote vs. apterygote insects, Hwang et al., 2000; loss of `E23-7` and deletions in `E23-1/2, 13, 14` diagnosing litostome ciliates, Vďačný et al., 2012, `PMC3350698`), Length-Variable Regions (LVRs), and non-canonical base pairs (`A·G`, `U·U`). |
| **Family** | Compensatory Base Changes (CBCs) across paired stems (e.g., `A–U` mutating to `G–C` dozens of bases apart across `E23-8..14`), internal loop/bulge geometry, local indel patterns. |
| **Genus / Species** | Fast-evolving unpaired hairpin loop primary motifs, fine-scale CBCs, and minor loop length differences. |

### 2.3 Why Classical 6-mer Baselines (`Model A`) Hit a Ceiling
Converting a ~380–400 bp V4 read into a normalized bag of 6-mers erases:
1. **Amplicon length (LVRs / indels)**—which varies by 40–100+ bp across eukaryotic clades.
2. **Motif position**—whether a motif lies in the conserved 5'/3' anchor stems or the central E23 expansion core.
3. **Long-range stem pairings & CBCs**—bases paired across a stem sit dozens of nucleotides apart and never co-occur in a 6-mer.
4. **Mutation robustness**—a single point mutation in a novel genus shatters 6 consecutive 6-mers simultaneously.

---

## 3. Representation Learning: Why RNA-BERT (`RiNALMo-giga`) + Tabular Features

### 3.1 How RNA Masked Language Modeling Learns 3D Helices Zero-Shot
Unlike DNA language models, an **RNA BERT** pretrained via Masked Language Modeling (MLM) on millions of unannotated non-coding RNAs (heavily dominated by rRNAs and tRNAs) is forced to learn RNA folding physics. If position $45$ in a V4 stem is masked and position $180$ on the opposite side of the helix is a `G`, multi-head self-attention must attend directly across the sequence to position $180$ to predict `C`/`U`.
* **RNA-km (2024)** demonstrated that raw attention maps from an unlabeled 12-layer RNA BERT predict secondary structure and long-range pseudoknots zero-shot.
* **RiNALMo (2025)** (`multimolecule/rinalmo-giga`, 650M parameters, 33-layer Pre-Norm Transformer, $1{,}280$-d hidden size, 20 attention heads, Rotary Position Embeddings [RoPE], SwiGLU FFNs) generalizes to completely unseen RNA families on base-pairing prediction. Its **RoPE** positional encoding makes it resilient to minor 2–5 bp 5'/3' primer-trimming jitter, and its 1,022-token context window covers 100% of V4 amplicons without truncation.

### 3.2 Dual-Modal Feature Specification
To combine learned structural representations with explicit physical/compositional priors that survive real-world primer trimming and 1–2% Illumina sequencing noise, every sequence is represented by two modalities:

1. **Block 1 — Frozen `multimolecule/rinalmo-giga` Token Embeddings:**
   * `RnaTokenizer` converts DNA `T` $\rightarrow$ RNA `U` and natively handles IUPAC ambiguity codes (`N`, `R`, `Y`).
   * Outputs per-nucleotide contextual embeddings $H \in \mathbb{R}^{L \times 1280}$ (stored in FP16 HDF5, excluding `[CLS]`, `[EOS]`, `[PAD]`).
   * **Why Frozen:** Fine-tuning a 650M-parameter transformer on $46{,}509$ sequences risks catastrophic forgetting and overfitting to database length artifacts; freezing acts as a strong structural regularizer.
2. **Block 2 — 8 External Tabular Composition Scalars (`v4_tabular_features.tsv`):**

| # | Feature Name | Formula / Definition | Biological & Lab Rationale |
| :---: | :--- | :--- | :--- |
| 1 | `seq_len` | Total nucleotide count $L$ | Captures V4 Length-Variable Regions (40–100+ bp clade shifts outweigh 2–5 bp trimming jitter). |
| 2 | `gc_global` | $(G + C) / L$ | Clade-level mutational bias (e.g., Haptophyta). |
| 3 | `gc_skew` | $(G - C) / (G + C + \epsilon)$ | Strand-specific purine/pyrimidine asymmetry; length-invariant. |
| 4 | `at_skew` | $(A - T) / (A + T + \epsilon)$ | Complements `gc_skew` for AT-rich lineages and unpaired loops. |
| 5 | `gc_5prime` | GC fraction of first $33\%$ ($0 \dots L/3$) | Isolates conserved 5' anchor stem without fragile fixed indices. |
| 6 | `gc_mid` | GC fraction of middle $33\%$ ($L/3 \dots 2L/3$) | Isolates hypervariable central E23 expansion core. |
| 7 | `gc_3prime` | GC fraction of final $33\%$ ($2L/3 \dots L$) | Isolates conserved 3' anchor stem; indel-immune positional profile. |
| 8 | `dinuc_entropy` | $-\sum_{i=1}^{16} p_i \log_2 p_i$ over `AA`..`TT` | Separates low-complexity AT-rich loop expansions from structured stems. |

*Explicitly Excluded:* Thermodynamic MFE folders (`ViennaRNA`—cut amplicon ends cause mis-folding), fixed-index base features (broken by 1-bp indels), and max homopolymer length (corrupted by PCR/Illumina artifacts).

---

## 4. Feature Extraction & Zero-Shot Embedding Probing

### 4.1 Full PR2 Extraction Statistics (`extract_rinalmo_features.py`)
* **Hardware:** NVIDIA RTX 4060 (8.24 GB VRAM, AMP FP16, `batch_size = 8`, length-sorted batching, resumable HDF5 append mode).
* **Runtime:** **38 minutes** for all $46{,}509$ deduplicated PR2 18S V4 sequences.
* **Artifacts Generated:**
  * `rinalmo_giga_raw.h5` (**46 GB**, FP16, $46{,}509$ datasets of shape `(L, 1280)`, length min/median/max = `42 / 381 / 1020`, **0 NaNs, 0 Infs**).
  * `v4_tabular_features.tsv` (**3.8 MB**, 8 raw scalars; `StandardScaler` always fit strictly on training splits to prevent leakage).

### 4.2 Zero-Shot Centroid Probing (`analyze_embeddings.py` on `seed100`)
Before training any neural network, pooling strategies were benchmarked zero-shot on the `seed100` `holdout_genus` dev split (**Ref:** $34{,}457$ seqs across $14{,}311$ genera; **Query:** $5{,}740$ seqs = $3{,}316$ known + $2{,}424$ novel) by computing cosine similarity to L2-normalized genus centroids:

| Pooled View | Dimensions | Known Genus Acc (14,311-way) | Known-vs-Novel AUROC |
| :--- | :---: | :---: | :---: |
| `mean` | 1,280 | `0.4647` | `0.5897` |
| **`max`** | **1,280** | **`0.6809`** | **`0.6734`** |
| `mean + max` | 2,560 | `0.6568` | `0.6598` |
| `3-seg mean` (5' / Mid / 3') | 3,840 | `0.5166` | `0.5972` |
| `8 tabular only` | 8 | `0.1562` | `0.5154` |

**Key Insight:** Global `max` pooling crushed `mean` pooling by **+21.6%** (`68.1%` vs. `46.5%`) zero-shot. Because ~70% of V4 is conserved stem background, mean pooling washes out sharp, localized genus-diagnostic hairpin loop activations, whereas max pooling acts as a motif detector. This directly motivated the **3-tier rank-specific attention + Genus max-pooling** architecture.

---

## 5. Neural Architecture: `RiNALMo-HierAttn` (Per-Seed & Ensemble)

Each seed (`42`, `43`, `44`) of `RiNALMoHierAttn` contains **$20{,}202{,}179$ trainable parameters** on the full PR2 bundle (**$60{,}606{,}537$** across the 3-seed ensemble; $19.58\text{M}$ on `seed100`).

### 5.1 Parameter Budget Summary

| Module / Stage | Status | Params (1 Seed) | Params (3-Seed Ensemble) | Share of Trainable | Architectural Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `multimolecule/rinalmo-giga` | Frozen (FP16) | ~650,000,000 | ~650,000,000 (shared) | — | Contextual RNA/DNA token encoder (33L, 1280-d, RoPE) |
| Multi-Scale 1D-CNN Front-End | Trainable | 3,933,696 | 11,801,088 | 19.5% | Local motif & k-mer compression (`1280 -> 512`) |
| Rank-Specific Light Attention | Trainable | 6,030,848 | 18,092,544 | 29.9% | Masked variable-length sequence pooling per rank |
| Tabular MLP Branch | Trainable | 704 | 2,112 | `<0.1%` | Encodes 8 sequence-composition stats into `64-d` |
| Hierarchical Projection MLPs | Trainable | 1,151,488 | 3,454,464 | 5.7% | Multimodal fusion & `512-d` `z_genus` metric space |
| Cosine Classifier Heads | Trainable | 9,085,443 | 27,256,329 | 45.0% | Hyperspherical classification across `17,745` classes |
| **Total Trainable** | **Trainable** | **20,202,179** | **60,606,537** | **100%** | End-to-end downstream hierarchical classifier |

### 5.2 Stage-by-Stage Specification
1. **Stage A — Multi-Scale 1D-CNN Front-End ($3{,}933{,}696$ params):**
   * Parallel `conv_k3` (`Conv1d(1280 -> 256, k=3, pad=1)`, sharp 3-mer/CBC motifs) and `conv_k9` (`Conv1d(1280 -> 256, k=9, pad=4)`, broader hairpin/stem geometry) concatenated to `(B, L, 512)` $\rightarrow$ `LayerNorm(512)` $\rightarrow$ `GELU` $\rightarrow$ `Dropout(0.25)` $\rightarrow$ strict boolean padding mask.
2. **Stage B — 3-Tier Rank-Specific `MaskedLightAttention` ($6{,}030{,}848$ params):**
   * Adapted from Stärk et al. (2021) to eliminate gradient conflict between deep conserved stems and hypervariable genus loops. Padded positions are masked to $-10^4$ prior to softmax/max:
     * `attn_order`: `Conv1d(512 -> 512, k=9)` $\rightarrow$ `(B, 512)`
     * `attn_family`: `Conv1d(512 -> 512, k=9)` $\rightarrow$ `(B, 512)`
     * `attn_genus`: `Conv1d(512 -> 512, k=5)` concatenated with **masked global max pooling** $\rightarrow$ `(B, 1024)`
3. **Stage C — Tabular Composition Branch ($704$ params):**
   * `Linear(8 -> 64) -> LayerNorm(64) -> GELU -> Dropout(0.1)` $\rightarrow$ `(B, 64)`.
4. **Stage D — Multimodal Fusion & Metric Projection (`proj_order`, `proj_family`, `proj_genus`; $1{,}151{,}488$ params):**
   * Fuses rank-specific pooled sequence vectors with the `64-d` tabular embedding into `512-d` spaces (`Linear -> LayerNorm(512) -> GELU -> Dropout(0.2)`).
   * A PyTorch forward hook captures `z_genus` $\in \mathbb{R}^{512}$ and L2-normalizes it onto the unit hypersphere:
     $$\hat{z}_q^{(m)} = \frac{z_{\text{genus}}}{\| z_{\text{genus}} \|_2} \in \mathbb{R}^{512}$$
5. **Stage E — Hyperspherical `CosineClassifier` Heads ($9{,}085{,}443$ params):**
   * Bias-free cosine classifiers eliminate long-tail weight-norm collapse across rare (1–2 sequence) genera and bound logits to $[-\alpha, +\alpha]$ with learnable temperature (`init_scale = 16.0`, capped at `max_scale = 30.0` in v2):
     $$\text{logits} = \exp(\text{log\_scale}) \cdot \left(\frac{z}{\|z\|_2} \cdot \frac{W^\top}{\|W\|_2}\right)$$
   * **Class Counts (`prod_full_pr2`):** `head_order` (`684`), `head_family` (`1,559`), `head_genus` (`15,502`).

### 5.3 Complete Forward Dataflow
```text
DNA Sequence (length L)
  │
  ├──► [Frozen RiNALMo-giga: 33 layers, 1280-d, RoPE + SwiGLU] ──► H: (B, L, 1280) + Mask M: (B, L)
  │                                                                      │
  │                                        ┌─────────────────────────────┴─────────────────────────────┐
  │                                        ▼                                                           ▼
  │                              conv_k3: Conv1d(1280→256, k=3, pad=1)                        conv_k9: Conv1d(1280→256, k=9, pad=4)
  │                                        └─────────────────────────────► Concat (B, L, 512) ◄────────┘
  │                                                                      │
  │                                                         LayerNorm(512) + GELU + Dropout(0.25)
  │                                                                      │
  │                          ┌───────────────────────────────────────────┼───────────────────────────────────────────┐
  │                          ▼                                           ▼                                           ▼
  │              attn_order (k=9, masked)                      attn_family (k=9, masked)                   attn_genus (k=5, masked)
  │                    (B, 512)                                    (B, 512)                                + Masked Global Max (1024-d)
  │                        │                                           │                                           │
  ├──► Tabular (8-d) ──► tab_mlp (8→64, LN, GELU, Drop0.1) ────────────┼───────────────────────────────────────────┤
  │       (StandardScaler)      (B, 64)                                 │                                           │
  │                        │                                           ▼                                           ▼
  │                        └──────────────────► proj_order (576→512) ──► proj_family (576→512) ──────────► proj_genus (1088→512)
  │                                                   │                       │                                   │
  │                                                   ▼                       ▼                       [Forward Hook: z_genus (512-d)]
  │                                          CosineClassifier(684)   CosineClassifier(1559)         CosineClassifier(15502)
```

### 5.4 Multi-Seed Ensemble, 1-NN OOD Gate & Constrained Tree Decoding
1. **3-Seed Probability Averaging:** Softmax probabilities are averaged across seeds `42, 43, 44` to produce $\bar{p}_O, \bar{p}_F, \bar{p}_G$.
2. **1-NN Reference Cosine Similarity Gate:** Each seed maintains a precomputed, L2-normalized reference embedding bank $R^{(m)} \in \mathbb{R}^{46509 \times 512}$ (FP16 `.pt`). For query $q$:
   $$s_q = \frac{1}{3} \sum_{m=1}^{3} \max_{r \in \{1 \dots 46509\}} \left( \hat{z}_q^{(m)} \cdot R_r^{(m)\top} \right)$$
   Genus probability is gated via power scaling (`knn_power` $\gamma = 2.0$):
   $$\tilde{p}_G(q) = \bar{p}_G(q) \cdot (s_q)^{\gamma}$$
   In-distribution queries ($s_q \approx 0.99$) retain $\approx 98\%$ of their confidence, whereas OOD queries ($s_q \approx 0.65$) are sharply suppressed to $\approx 42\%$, falling cleanly below $\tau = 0.55\text{–}0.60$.
3. **Constrained 3-Head PR2 Tree Decoding (`decode_batch_3head_knn`):** Traverses top-down along a static DAG compiled from `ref.tax.tsv` (`Domain..Order` from `head_order`, `Family` from `head_family` restricted to valid children of the chosen Order, `Genus` from `head_genus` restricted to valid children of the chosen Family), guaranteeing **100% PR2 tree consistency** and **monotonically non-increasing confidences**.

---

## 6. Iterative Engineering Log & Benchmark Scoreboard (`seed100`)

Evaluated strictly on `seed100` (`holdout=genus`: Ref $34{,}457$ seqs / $14{,}311$ genera; Internal Val $4{,}708$ seqs; Query $5{,}740$ seqs).

### 6.1 Iteration History (What Failed & How We Fixed It)
1. **Run 1 (`pred_rinalmo_hier_attn.tsv`, 25 epochs, 58.5m):**
   * *Setup:* Kendall homoscedastic uncertainty weighting + Cosine `max_scale=64.0` + bottom-up Genus-only marginalization.
   * *Outcome:* Val O/F/G `0.9450 / 0.9055 / 0.5338`; beat `modelA_reg_ens5` on Known Exact (`0.624` vs `0.487` at `@0.5`), but collapsed on Novel Exact (`0.175` at `@0.8`) and overcalled (`0.495` at `@0.5`, `flag AUC = 0.730`).
   * *Root Causes:* (a) Kendall weighting misread Genus's higher starting CE ($\ln(14311) \approx 9.57$) as noise and crushed Genus weight to `0.18`; (b) ignored the 94.5% Order and 90.7% Family heads at inference; (c) `max_scale=64.0` over-sharpened novel logits.
2. **Run 2 (`v2`, 35 epochs, 82.2m):**
   * *Fixes:* Replaced Kendall with **FAMO** (Fast Adaptive Multitask Optimization, Liu et al., NeurIPS 2023—put `0.69` weight on Genus early and converged to balanced `0.34 / 0.33 / 0.33`); implemented **3-Head Hierarchical PR2 Decoding**; capped Cosine `max_scale=30.0`; added auto-checkpointing + `--eval-only` (~23s/run).
   * *Outcome:* Val O/F/G climbed to **`0.9463 / 0.9061 / 0.5554`**. `v2_cos0.0` jumped `@0.8` Novel Exact from `0.175` $\rightarrow$ **`0.504`**.
3. **Supervised `z_genus` 1-NN Gate vs. Raw RiNALMo 1-NN:**
   * Frozen raw `1280-d` max-pooled RiNALMo 1-NN scored only **`0.576` AUC** (anisotropy—ruled out).
   * Supervised `512-d` `z_genus` 1-NN lifted single-model `flag AUC` from `0.742` $\rightarrow$ **`0.761` (`p=2.0`)** with zero retraining.
4. **3-Seed Ensemble (`ens3`, Seeds 42+43+44):**
   * Cut Known Misclassification by **~20–25%** across all cutoffs (`0.121 -> 0.098` at `@0.5`, `0.055 -> 0.043` at `@0.8`) and pushed pure-RiNALMo `flag AUC` to **`0.764`**.
5. **Heterogeneous Blending (`RiNALMo ens3` + `modelA_reg_ens5`):**
   * Combining distinct model families delivered the largest AUC jump (`+0.019`), taking **#1 overall (`0.783` flag AUC)** with the lowest error rates across all cutoffs.

### 6.2 Final `seed100` (`holdout=genus`) Scoreboard

| Model | flag AUC | Known Exact (`@0.5 / @0.8 / @0.95`) | Known Misclass (`@0.5 / @0.8 / @0.95`) | Novel Exact (`@0.5 / @0.8 / @0.95`) | Novel Overcall (`@0.5 / @0.8 / @0.95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`blend_rinalmo_ens3_p2_modelA_ens5`** | **`0.783`** | `0.505 / 0.251 / 0.014` | **`0.056 / 0.024 / 0.011`** | `0.634 / 0.652 / 0.535` | `0.123 /` **`0.024 / 0.000`** |
| **`modelA_reg_ens5`** *(5-model baseline)* | `0.781` | `0.487 / 0.256 / 0.047` | `0.068 / 0.026 / 0.012` | **`0.666 / 0.662`** `/ 0.505` | **`0.120`** `/ 0.028 / 0.004` |
| **`blend_rinalmo_p2_modelA_reg`** *(1+1)* | `0.779` | `0.502 / 0.235 / 0.004` | `0.056 / 0.025 /` **`0.010`** | `0.606 / 0.638 / 0.509` | `0.124 / 0.022 / 0.000` |
| **`blend_rinalmo_ens3_p1_modelA_ens5`** | `0.778` | `0.544 / 0.295 / 0.036` | `0.062 / 0.024 / 0.011` | `0.603 / 0.644 / 0.534` | `0.164 / 0.035 / 0.002` |
| **`rinalmo_v2_ens3_knn_p2.0`** *(pure RiNALMo)* | `0.764` | `0.526 / 0.279 / 0.041` | `0.098 / 0.043 / 0.023` | `0.596 / 0.660 /` **`0.606`** | `0.190 / 0.040 / 0.002` |
| **`rinalmo_v2_ens3_knn_p1.0`** *(pure RiNALMo)* | `0.760` | `0.583 / 0.391 / 0.117` | `0.119 / 0.049 / 0.023` | `0.521 / 0.625 / 0.603` | `0.284 / 0.081 / 0.006` |
| **`rinalmo_v2_knn_p2.0`** *(1 model)* | `0.761` | `0.535 / 0.292 / 0.047` | `0.121 / 0.055 / 0.031` | `0.555 /` **`0.668 / 0.624`** | `0.224 / 0.045 / 0.002` |
| **`nb_k7`** *(Naive Bayes baseline)* | `0.748` | **`0.733 / 0.636 / 0.536`** | `0.159 / 0.084 / 0.049` | `0.235 / 0.422 / 0.481` | `0.618 / 0.335 / 0.194` |
| **`rinalmo_hier_attn`** *(Run 1)* | `0.730` | `0.624 / 0.528 / 0.413` | `0.181 / 0.084 / 0.033` | `0.188 / 0.175 / 0.084` | `0.495 / 0.255 / 0.115` |

---

## 7. Production Model Bundle (`prod_full_pr2`) & 4-Layer ML Pipeline

Trained on **100% of deduplicated PR2 18S V4** (`46,509` sequences; `40,680` train / `5,829` internal val; zero held-out genera; 35 epochs; ~5h 38m total overnight run on RTX 4060):

* **`ckpt_rinalmo_prod_s42.pt`:** Best Val O/F/G = **`95.39% / 91.66% / 57.37%`** (Epoch 30)
* **`ckpt_rinalmo_prod_s43.pt`:** Best Val O/F/G = **`95.57% / 91.15% / 57.18%`** (Epoch 31)
* **`ckpt_rinalmo_prod_s44.pt`:** Best Val O/F/G = **`95.37% / 91.04% / 57.11%`** (Epoch 34)
* **Cached Reference Embedding Banks:** `ref_z_genus_prod_s{42,43,44}.pt` (`46,509 x 512` FP16 each).
* **Taxonomy Tree:** `ref.tax.tsv` (filtered to the exact `46,509` IDs in `pr2_v4.fasta`, resolving `KeyError: 'Blondelia'`).

### 4-Layer Decoupled ML Pipeline

| Layer | Script | Inputs | Outputs | Compute Profile |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1: Representation** | `extract_rinalmo_features.py` | Raw `asvs.fasta` | `rinalmo_giga_raw.h5` (FP16) + `v4_tabular_features.tsv` | Heavy GPU (`batch_size=8`, run once) |
| **Layer 2: Inference & OOD Gate** | `predict_edna.py` | `.h5` + `.tsv` + `prod_full_pr2` | `pred.tsv` + `query_z_genus.pt` ($1536$-d ensemble) | Fast GPU (`batch_size=64`, AMP FP16) |
| **Layer 3: OOD Clustering & Analytics** | `compute_biodiversity.py` | `pred.tsv` + `query_z_genus.pt` + `counts.tsv` | `taxon_assignments.tsv`, Alpha/Beta matrices, `report_summary.json` | CPU (~2s) |
| **Layer 4: Service & Web Delivery** | `app/service.py` + FastAPI + Vercel | Multipart FASTA + CSVs | `Contract v1.0` JSONB + Interactive Web UI | Docker CUDA + Cloud |

---

## 8. Real-World Ecological Validation: Tara Oceans 18S V4 (`fixture_12`)

### 8.1 Dataset & Test Split
* **Source:** **Tara Oceans 18S V4 DADA2** (`nf-core/ampliseq 2.13`, Zenodo `17431325`), paired with published `PR2`, `EukRibo`, and `Eukaryome` baselines (`DADA2`, `VSEARCH`, `IDTAXA`).
* **Fixture (`fixture_12`):** 12 real ocean samples ($\ge 5{,}000$ reads each, ranging from $7{,}925$ in `A100000164` to $87{,}278$ in `A100000037`) and **601 ASVs** ($\ge 10$ total reads, 100% matched across FASTA, counts, and baselines).
* **Runtime:** **44 seconds total** (`27s` RiNALMo extraction + `17s` 3-seed ensemble inference, 46k similarity search, OOD clustering, and full biodiversity analytics).

### 8.2 Novelty Gate Validation vs. `pr2_vsearch_similarity` ($\tau = 0.55$)
* **Partitioning:** **`438` Known ASVs (`72.9%`)** assigned to named PR2 genera; **`163` Novel ASVs (`27.1%`)** resolved into **`157` Putative Novel Genera** (`Parent__NovelGen_###`), with top novel clusters recurring across 7–10 of the 12 independent ocean samples.

| Model Status | Count (with VSEARCH hit) | Mean Identity | Median Identity | Min Identity | Max Identity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Known** | `438 / 438` | **`98.86%`** | **`99.5%`** | `90.7%` | `100.0%` |
| **Novel** | `144 / 163` | **`94.63%`** | **`95.5%`** | `81.2%` | `100.0%` |

* **Extreme Dark Taxa Catch Rate:** **19 / 19 (`100%`)** of ASVs with *no PR2 VSEARCH hit at all* were flagged as `Novel`.

### 8.3 Taxonomic Agreement vs. Published Tara Oceans Baselines

| Tara Baseline Classifier | Subset | Order Exact Match | Family Exact Match | Genus Exact Match |
| :--- | :--- | :---: | :---: | :---: |
| **`pr2_dada2_taxonomy`** | All 601 ASVs | `85.3%` (443 named) | `83.8%` (426 named) | `61.4%` (223 named) |
| **`pr2_dada2_taxonomy`** | **Our 438 Known** | **`89.8%`** (352 named) | **`88.6%`** (343 named) | **`66.1%`** (171 named) |
| **`pr2_vsearch_taxonomy`** | All 601 ASVs | `81.1%` (449 named) | `77.3%` (454 named) | `47.7%` (260 named) |
| **`pr2_vsearch_taxonomy`** | **Our 438 Known** | **`87.1%`** (342 named) | **`84.3%`** (345 named) | **`56.2%`** (178 named) |
| **`pr2_idtaxa_taxonomy`** | All 601 ASVs | `74.3%` (389 named) | `75.8%` (327 named) | `58.7%` (184 named) |
| **`pr2_idtaxa_taxonomy`** | **Our 438 Known** | **`78.5%`** (331 named) | **`78.5%`** (288 named) | **`60.3%`** (156 named) |

### 8.4 Ecological Contrasts Surfaced by the Biodiversity Engine
All 12 samples achieved **`99.87% – 100.00%`** Chao–Jost sample coverage:
* **Highest-Diversity Balanced Community (`A100000396`):** $^0D = 161.0$ genera (`94` known, `67` novel), $^1D = 25.28$, $^2D = 14.31$, Pielou $= 0.6357$, widest evolutionary breadth (`Embedding-MPD = 0.8387`).
* **Dominated / Bloom-Like Community (`A100000357`):** $^0D = 32.0$ genera (`19` known, `13` novel), $^2D = 2.37$, low evenness (`0.4299`), narrowest evolutionary spread (`Embedding-MPD = 0.5694`).
* **Dark-Taxa Hotspots:** `A100000005` (`27.45%` novel read share), `A100000360` (`24.17%`), and `A100000357` (`23.83%`) contrasted sharply with well-characterized sites `A100000393` (`4.72%`) and `A100000398` (`4.78%`).

---

## 9. Full-Stack Web Platform Architecture (`eDNA Explorer`)

### 9.1 System Topology

| Layer | Technology / Runtime | Network & Exposure | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **Frontend (UI)** | React, TypeScript, Vite, D3/Charts | Public HTTPS via **Vercel** (`e-dna-sigma.vercel.app`) | File ingestion UI, interactive $\tau$ slider, taxonomy/novelty/embedding charts, SVG/PNG figure export. |
| **Edge Ingress** | **ngrok** (Static Domain) | Public HTTPS (`earthlike-schedule-preset.ngrok-free.dev`) $\rightarrow$ `localhost:7860` | Securely bridges Vercel frontend to local GPU host without exposing raw ports. |
| **Backend API** | **FastAPI** (Python, Uvicorn) | Docker Compose (`port 7860`, bridge `edna-net`) | Multipart validation, QC filtering, ML orchestration, CPU biodiversity engine, $\tau$ re-thresholding, DB persistence. |
| **ML Inference Service** | **PyTorch CUDA 12.6**, `multimolecule` (`edna-ml-service:latest`) | **Private** Docker internal network (`http://ml-service:8001` on `edna-net`) | GPU inference (`RiNALMo-HierAttn-Ens3`), 8-rank PR2 prediction, 1-NN novelty clustering, 2D SVD embedding projection. |
| **Persistence** | **Supabase** (PostgreSQL + JSONB) | Cloud TLS connection from Backend | Durable storage for `analysis_runs`, `classification_results` (`Contract v1.0` JSONB), and `biodiversity_analyses`. |

### 9.2 Containerization & Key Runtime Fixes
* **Base Image:** `pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime`.
* **Dependency Resolution:** Installed `multimolecule` and explicitly ran `pip uninstall -y torchvision` to eliminate a PyTorch C++ operator binary mismatch (`RuntimeError: operator torchvision::nms does not exist`) triggered when `multimolecule` upgraded `torch`.
* **2D Latent Embedding Projection (`extras.embedding_2d`):** Patched `~/edna_ml_service/app/service.py` to compute `_load_embedding_2d_map(out_dir / "query_z_genus.pt")` inside `_run_pipeline()` *prior* to temporary directory cleanup (`shutil.rmtree`), passing the `(x, y)` coordinates cleanly into `_build_contract_v1()`.

### 9.3 Contract v1.0 Payload & Zero-GPU Re-Thresholding
`Contract v1.0` acts as a strict, versioned boundary between ML and web layers. Each sequence stores its 8-rank `lineage`, `confidences`, `assigned_depth`, `status`, and an extensible `extras` dictionary:
```json
"extras": {
  "novelty": {
    "score": 0.42,
    "method": "z_genus_1nn_cosine_gate_p2.0",
    "knn_1nn_similarity": 0.58,
    "putative_novel_genus": "NOVEL_GENUS_01"
  },
  "embedding_2d": {
    "x": 3.41215,
    "y": -1.88402
  }
}
```
When a user drags the $\tau$ slider in the browser (`POST /api/runs/{run_id}/reapply-threshold`), FastAPI recalculates `assigned_depth` from the immutable stored confidences, recomputes taxonomy-dependent biodiversity metrics from the stored abundance matrix, and updates Supabase—with **zero GPU calls**.

---

## 10. Ecological, Biodiversity & Latent Space Mathematics

All ecological calculations in `biodiversity_service.py` and `compute_biodiversity.py` run in pure NumPy/Python with strict `NaN`/`Infinity` sanitization:

1. **Alpha Diversity (Per Sample):**
   * **Shannon Index ($H'$):** $H' = -\sum_{i=1}^{S} p_i \ln(p_i)$
   * **Simpson Diversity ($1 - D$):** $1 - \sum_{i=1}^{S} p_i^2$
   * **Pielou's Evenness ($J'$):** $J' = H' / \ln(S)$
   * **Hill Numbers:** $^0D = S$, $^1D = \exp(H')$, $^2D = 1 / \sum p_i^2$
2. **Beta Diversity & 2D PCoA ($\ge 2$ Samples):**
   * **Bray-Curtis Dissimilarity:** $BC_{jk} = \frac{\sum_i |x_{ij} - x_{ik}|}{\sum_i (x_{ij} + x_{ik})}$
   * **2D Classical MDS (PCoA):** Eigen-decomposition of the double-centered squared Bray-Curtis matrix with negative-eigenvalue clipping for semi-metric stability.
3. **Exact Analytical Rarefaction (Hurlbert, 1971):**
   Computed via `math.lgamma` to avoid Monte Carlo variance and integer overflow on high-depth Tara Oceans samples:
   $$E[S_m] = \sum_{i=1}^{S} \left(1 - \exp\left(\ln\binom{N - n_i}{m} - \ln\binom{N}{m}\right)\right)$$
   where $\ln\binom{a}{b} = \text{lgamma}(a+1) - \text{lgamma}(b+1) - \text{lgamma}(a-b+1)$ (and the inner term is $0$ when $N - n_i < m$).
4. **Alignment-Free Embedding Diversity & OOD Clustering:**
   * **Concatenated Ensemble Embedding:** $\hat{Z}_q = \frac{[\hat{z}_q^{(1)} \;\Vert\; \hat{z}_q^{(2)} \;\Vert\; \hat{z}_q^{(3)}]}{\|\cdot\|_2} \in \mathbb{R}^{1536}$
   * **Parent-Scoped OOD Clustering:** Average-linkage agglomerative clustering on cosine distance ($1 - \hat{Z}_i \cdot \hat{Z}_j$) with cutoff `cluster_dist = 0.18`.
   * **Within-Sample Spread (Rao's Q / Embedding-MPD):** $Q(p) = p^\top D p$
   * **Between-Sample Evolutionary Distance (Energy Distance):** $\mathcal{E}(p, q) = \sqrt{\max(2 p^\top D q - p^\top D p - q^\top D q,\; 0)}$
5. **2D Latent Space Projection (`extras.embedding_2d`):**
   Mean-centered Singular Value Decomposition (SVD/PCA) on `query_z_genus.pt`:
   $$Z_{\text{centered}} = U \Sigma V^\top, \quad \text{coords}_{2\text{D}} = U_{:, :2}\,\Sigma_{:2}$$

---

## 11. Interactive Visualization Suite (Pack A, Pack B & ML Embedding Map)

Every visualization supports both **Abundance-Weighted** and **Unweighted (FASTA-only)** modes, stays synchronized with the live $\tau$ slider, and provides one-click **SVG / 2x PNG** publication export:

1. **Diversity & Ordination Tab:** Alpha diversity KPIs & sortable per-sample table, rank-toggleable Relative Abundance stacked bars, Bray-Curtis/Jaccard dissimilarity heatmaps, and metadata-colored 2D PCoA scatter plots.
2. **Taxonomy Explorer Tab (Pack A):**
   * **Interactive Collapsible Taxonomy Tree (`TaxonomyTree.tsx`):** `Root -> Supergroup -> ... -> Genus` dendrogram; node size = read abundance, color = confidence/novelty; click to expand/collapse.
   * **Krona-Style Zoomable Sunburst (`TaxonomySunburst.tsx`):** Concentric PR2 rings with click-to-zoom and breadcrumb navigation.
   * **Taxonomic Flow Sankey (`TaxonomySankey.tsx`):** Multi-column flow (`Supergroup -> Class -> Family -> Genus`) highlighting drop-offs into `Unassigned` and `Putative Novel Genus`.
3. **Novelty & Diagnostics Tab (Pack B + ML Latent Map):**
   * **Novelty vs. Confidence Quadrant Map (`NoveltyQuadrantMap.tsx`):** `1-NN Similarity` vs. `Genus Confidence` bubble plot separating *Confident Known*, *Ambiguous Known*, *Rare Novel*, and *High-Priority Novel* ASVs; clicking any bubble opens `SequenceDetailDrawer`.
   * **Putative Novel Genus Cluster Explorer (`NovelClusterExplorer.tsx`):** Card grid grouping novel ASVs by cluster ID with nearest known lineage and per-sample mini bar charts.
   * **Sample Rarefaction Curves (`RarefactionChart.tsx`):** Hurlbert analytical curves colored by metadata with `min_sample_depth` reference line.
   * **2D Latent Embedding Space Map (`EmbeddingSpaceMap.tsx`):** Interactive `PC1` vs. `PC2` scatter plot of `extras.embedding_2d` with color-by selectors (`Supergroup`, `Class`, `Novelty Status`, `Confidence`), purple-halo diamond markers for putative novel genera, abundance-scaled radii, and click-to-inspect integration.

---

## 12. Live Production Verification Results (`run-20261206-b46e3a38`)

Verified end-to-end on **`https://e-dna-sigma.vercel.app/`** on **December 6, 2026** using a live Tara Oceans 18S V4 upload (**100 ASVs**, **5 Samples**, **Abundance-Weighted Mode**, active operating cutoff $\tau = 0.60$):

### 12.1 Classification & Resolution Summary ($\tau = 0.60$)
* **Run ID:** `run-20261206-b46e3a38` | **Status:** `Completed` | **Model:** `RiNALMo-HierAttn-Ens3 (vprod_full_pr2_v1.0)`
* **Total Sequences Evaluated:** `100 ASVs`
* **Fully Assigned to Genus (`8/8`):** **`76` (`76.0%`)**
* **Partially Assigned (Intermediate Rank, e.g., `7/8` Family):** **`24` (`24.0%`)**
* **Unassigned at Root (`< tau`):** **`0` (`0.0%`)**
* **QC Rejected (`<200 bp` or non-ACGT):** **`0` (`0.0%`)**

### 12.2 Aggregate Biodiversity KPIs
* **Total Reads Analyzed:** **`1,539,673`**
* **Mean Shannon Diversity ($H'$):** **`2.910`**
* **Mean Simpson Diversity ($1 - D$):** **`0.906`**
* **Mean Novel Read Share:** **`21.6%`**

### 12.3 Per-Sample Alpha Diversity (Live UI Output)

| Sample ID | Total Reads | Observed ASVs | Assigned Genera ($\tau=0.60$) | Shannon ($H'$) | Simpson ($1 - D$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `X000001235` | `169,492` | `69` | `29` | `3.609` | `0.966` |
| `X000001334` | `333,658` | `54` | `23` | `2.486` | `0.861` |
| `X000001338` | `432,145` | `62` | `25` | `2.401` | `0.843` |
| `X000001343` | `346,801` | `62` | `25` | `3.125` | `0.938` |
| `X000001727` *(5th sample)* | `257,577` *(residual)* | — | `21` | — | — |

### 12.4 Live Visual Verification
All views rendered cleanly from Supabase persistence:
* **Taxonomy Tree:** Resolved root Eukaryota across `Obazoa` (`Opisthokonta`), `TSAR` (`Rhizaria`, `Alveolata`, `Stramenopiles`), and `Archaeplastida` (`Chlorophyta`) with abundance-scaled nodes and confidence color coding.
* **Novelty vs. Confidence Quadrant Map:** Cleanly separated `Confident Known` (`Obazoa`, `TSAR`, `Archaeplastida`) from `High-Priority Novel` (`TSAR (Novel)` diamond markers) at `Novelty Cutoff = 0.80`.
* **2D Latent Embedding Space Map:** Rendered all 100 sequences projected from `z_genus` with purple-halo diamonds marking putative novel genera.

---

## 13. Key Architectural Decisions & Engineering Lessons Learned

1. **FASTA-Only ML Boundary:** Keeping abundance tables, metadata, and biodiversity math in FastAPI (CPU) rather than `edna-ml-service` (GPU) prevents GPU bottlenecks and allows rapid ecological feature iteration without rebuilding the 10+ GB CUDA image.
2. **Open `extras` JSONB Extension Point:** Storing `Contract v1.0` in Supabase JSONB allowed adding `extras.embedding_2d` with **zero database migrations** and **zero backend schema changes**.
3. **FAMO Over Kendall Uncertainty Weighting:** On heavily imbalanced multitask hierarchies (684 Orders vs. 15,502 Genera), scale-invariant relative-rate balancing (FAMO) prevents fine-grained task starvation.
4. **Supervised Metric Space Over Raw Foundation Embeddings:** Frozen foundation embeddings suffer from anisotropy (`0.576` 1-NN AUC); projecting through a supervised hyperspherical cosine head (`z_genus`) unlocks clean OOD geometry (`0.764` pure / `0.783` blended AUC).
5. **Dual-Mode Graceful Execution:** Supporting both Abundance-Weighted and Unweighted (FASTA-only) modes ensures backward compatibility across all historical runs and partial lab uploads.

---

## 14. References & Data Provenance

* **PR2 v5.0.0 Reference Database:** Guillou, L. et al. (2013), *Nucleic Acids Research*; Vaulot, D. et al. (2021).
* **Tara Oceans 18S V4 DADA2 Dataset:** `nf-core/ampliseq 2.13` release, Zenodo Record `17431325` (`https://zenodo.org/records/17431325`).
* **18S rRNA V4 Structural Biology:** Hadziavdic et al. (2014, *PLoS ONE*); Hwang et al. (2000, *Zoological Science*); Vďačný et al. (2012, *Proc. R. Soc. B*, `PMC3350698`); Mills (2021, *BMC Ecology and Evolution*, `PMC8194223`); Ribosomal Operon Database (2024, `PMC11646303`).
* **Machine Learning Methods:** RiNALMo (2025, `multimolecule/rinalmo-giga`); RNA-km (2024); Light Attention (Stärk et al., 2021); Homoscedastic Uncertainty Weighting (Kendall et al., 2018); FAMO (Liu et al., NeurIPS 2023, `arXiv:2306.03792`).
* **Ecological Mathematics:** Hurlbert, S. H. (1971), *The Nonconcept of Species Diversity: A Critique and Alternative Parameters*, Ecology 52(4): 577–586.