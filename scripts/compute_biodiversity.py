#!/usr/bin/env python3
"""
SOTA eDNA Biodiversity & Dark-Taxa Clustering Engine (Layer 4).
Consumes:
  - pred.tsv          (from predict_edna.py / blend_preds.py)
  - query_z_genus.pt  (L2-normalized ensemble z_genus embeddings)
  - counts.tsv        (optional ASV x Sample read-count matrix)

Outputs (in --out-dir):
  - taxon_assignments.tsv     (ASV-level final taxonomy + Putative Novel Genus IDs)
  - taxa_counts.tsv           (Taxon x Sample read counts)
  - taxa_rel_abund.tsv        (Taxon x Sample relative abundances)
  - alpha_diversity.tsv       (Hill 0D/1D/2D, Chao-Jost coverage, Pielou J, Known vs Dark, Emb-MPD/MNTD)
  - beta_bray_curtis.tsv      (Abundance-weighted Bray-Curtis)
  - beta_aitchison.tsv        (Compositional CLR-Euclidean Aitchison)
  - beta_jaccard_total.tsv    (Presence/Absence Jaccard total)
  - beta_jaccard_turnover.tsv (Species Replacement component)
  - beta_jaccard_nestedness.tsv (Richness Difference component)
  - beta_embedding_energy.tsv (Tree-free evolutionary Energy Distance in z_genus space)
  - pcoa_aitchison.tsv        (PC1-PC3 coordinates + % variance explained)
  - report_summary.json       (Clean structured JSON bundle for downstream UI/API)
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

RANKS = [
    "Domain", "Supergroup", "Division", "Subdivision",
    "Class", "Order", "Family", "Genus"
]


def load_embeddings(emb_path: str):
    data = torch.load(emb_path, map_location="cpu", weights_only=False)
    ids = data["ids"]
    z = data["z_genus"].float().numpy()
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z = z / np.clip(norms, 1e-12, None)
    return {sid: z[i] for i, sid in enumerate(ids)}


def resolve_and_cluster_taxa(df_pred: pd.DataFrame, z_map: dict, tau: float, cluster_dist: float):
    """
    Assigns Known Genus if Genus_conf >= tau; otherwise stops at highest confident
    parent rank and clusters novel ASVs within that parent using z_genus cosine distance.
    """
    records = []
    novel_groups = defaultdict(list)

    for idx, row in df_pred.iterrows():
        sid = str(row["id"])
        g_conf = float(row["Genus_conf"])
        if g_conf >= tau:
            records.append({
                "id": sid,
                "status": "Known",
                "assigned_rank": "Genus",
                "final_taxon": str(row["Genus"]),
                "parent_taxon": str(row["Family"]),
                "Order": str(row["Order"]),
                "Family": str(row["Family"]),
                "Genus_pred": str(row["Genus"]),
                "Order_conf": float(row["Order_conf"]),
                "Family_conf": float(row["Family_conf"]),
                "Genus_conf": g_conf,
                "novelty_score": round(1.0 - g_conf, 4),
            })
        else:
            # Find highest confident parent rank
            stopped_rank = "Root"
            parent_name = "Eukaryota_Novel"
            for r in ["Family", "Order", "Class", "Subdivision", "Division", "Supergroup", "Domain"]:
                c_col = f"{r}_conf"
                if c_col in row and float(row[c_col]) >= tau:
                    stopped_rank = r
                    parent_name = str(row[r])
                    break
            rec = {
                "id": sid,
                "status": "Novel",
                "assigned_rank": stopped_rank,
                "final_taxon": "",  # filled after clustering
                "parent_taxon": parent_name,
                "Order": str(row["Order"]),
                "Family": str(row["Family"]),
                "Genus_pred": str(row["Genus"]),
                "Order_conf": float(row["Order_conf"]),
                "Family_conf": float(row["Family_conf"]),
                "Genus_conf": g_conf,
                "novelty_score": round(1.0 - g_conf, 4),
            }
            records.append(rec)
            novel_groups[parent_name].append(len(records) - 1)

    # Cluster novel ASVs within each parent taxon using average-linkage cosine distance
    total_novel_clusters = 0
    for parent_name, idxs in novel_groups.items():
        if len(idxs) == 1:
            total_novel_clusters += 1
            records[idxs[0]]["final_taxon"] = f"{parent_name}__NovelGen_001"
            continue

        vecs = np.stack([z_map[records[i]["id"]] for i in idxs], axis=0)
        dists = np.clip(pdist(vecs, metric="cosine"), 0.0, 2.0)
        Z = linkage(dists, method="average")
        labels = fcluster(Z, t=cluster_dist, criterion="distance")

        # Relabel sequentially 001, 002, ...
        uniq = sorted(set(labels))
        remap = {u: k + 1 for k, u in enumerate(uniq)}
        total_novel_clusters += len(uniq)
        for i, lbl in zip(idxs, labels):
            records[i]["final_taxon"] = f"{parent_name}__NovelGen_{remap[lbl]:03d}"

    return pd.DataFrame(records), total_novel_clusters


def chao_jost_coverage(counts: np.ndarray) -> float:
    n = counts.sum()
    if n <= 0:
        return 0.0
    f1 = np.sum(counts == 1)
    f2 = np.sum(counts == 2)
    if f1 == 0:
        return 1.0
    denom = (n - 1) * f1 + 2 * f2
    if denom == 0:
        return 1.0
    cov = 1.0 - (f1 / n) * (((n - 1) * f1) / denom)
    return float(np.clip(cov, 0.0, 1.0))


def hill_numbers(counts: np.ndarray):
    pos = counts[counts > 0]
    if len(pos) == 0:
        return 0.0, 0.0, 0.0, 0.0
    p = pos / pos.sum()
    d0 = float(len(pos))
    h = float(-np.sum(p * np.log(p)))
    d1 = float(math.exp(h))
    d2 = float(1.0 / np.sum(p ** 2))
    evenness = float(h / math.log(d0)) if d0 > 1 else 1.0
    return d0, d1, d2, evenness


def embedding_alpha(p: np.ndarray, D_cos: np.ndarray):
    """Abundance-weighted Embedding-MPD (Rao's Q) and Embedding-MNTD."""
    present = np.where(p > 0)[0]
    if len(present) <= 1:
        return 0.0, 0.0
    p_sub = p[present]
    D_sub = D_cos[np.ix_(present, present)]
    mpd = float(p_sub @ D_sub @ p_sub)
    # MNTD: nearest distinct taxon
    D_masked = D_sub.copy()
    np.fill_diagonal(D_masked, np.inf)
    mntd = float(np.sum(p_sub * np.min(D_masked, axis=1)))
    return mpd, mntd


def compute_pcoa(dist_mat: np.ndarray, sample_names: list):
    """Classical MDS / PCoA on a symmetric distance matrix."""
    n = dist_mat.shape[0]
    if n < 3:
        return pd.DataFrame({"sample": sample_names, "PC1": 0.0, "PC2": 0.0, "PC3": 0.0}), [0.0, 0.0, 0.0]
    D2 = dist_mat ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    pos_sum = np.sum(eigvals[eigvals > 0])
    coords = np.zeros((n, 3))
    var_exp = [0.0, 0.0, 0.0]
    for k in range(min(3, n)):
        if eigvals[k] > 0:
            coords[:, k] = eigvecs[:, k] * math.sqrt(eigvals[k])
            var_exp[k] = round(float(eigvals[k] / pos_sum * 100.0), 2) if pos_sum > 0 else 0.0

    df_pcoa = pd.DataFrame({
        "sample": sample_names,
        "PC1": np.round(coords[:, 0], 5),
        "PC2": np.round(coords[:, 1], 5),
        "PC3": np.round(coords[:, 2], 5),
    })
    return df_pcoa, var_exp


def main():
    ap = argparse.ArgumentParser(description="SOTA eDNA Biodiversity & Dark-Taxa Engine")
    ap.add_argument("--pred", required=True, help="Prediction TSV from predict_edna.py")
    ap.add_argument("--emb", required=True, help="Query z_genus .pt from predict_edna.py")
    ap.add_argument("--counts", default=None, help="Optional ASV x Sample counts TSV (first col = id)")
    ap.add_argument("--tau", type=float, default=0.55, help="Confidence threshold for Known Genus")
    ap.add_argument("--cluster-dist", type=float, default=0.18, help="Cosine distance for novel genus clustering")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df_pred = pd.read_csv(args.pred, sep="\t")
    z_map = load_embeddings(args.emb)

    # 1. Resolve Known vs Novel & Cluster Dark Taxa
    df_assign, n_novel_clusters = resolve_and_cluster_taxa(df_pred, z_map, args.tau, args.cluster_dist)
    df_assign.to_csv(os.path.join(args.out_dir, "taxon_assignments.tsv"), sep="\t", index=False)

    n_known_asvs = int((df_assign["status"] == "Known").sum())
    n_novel_asvs = int((df_assign["status"] == "Novel").sum())
    print(f"[INFO] ASVs: {len(df_assign)} | Known: {n_known_asvs} | Novel: {n_novel_asvs} -> {n_novel_clusters} Putative Novel Genera")

    # 2. Load or synthesize counts table (Quick Mode if --counts omitted)
    if args.counts:
        df_counts = pd.read_csv(args.counts, sep="\t")
        id_col = df_counts.columns[0]
        df_counts = df_counts.rename(columns={id_col: "id"})
        df_counts["id"] = df_counts["id"].astype(str)
        sample_cols = [c for c in df_counts.columns if c != "id"]
        df_merged = df_assign[["id", "final_taxon", "status"]].merge(df_counts, on="id", how="inner")
    else:
        sample_cols = ["Sample_All"]
        df_merged = df_assign[["id", "final_taxon", "status"]].copy()
        df_merged["Sample_All"] = 1

    # Collapse to Taxon x Sample matrices
    taxa_counts = df_merged.groupby(["final_taxon", "status"])[sample_cols].sum().reset_index()
    taxa_counts.to_csv(os.path.join(args.out_dir, "taxa_counts.tsv"), sep="\t", index=False)

    taxa_rel = taxa_counts.copy()
    for s in sample_cols:
        tot = taxa_rel[s].sum()
        taxa_rel[s] = taxa_rel[s] / tot if tot > 0 else 0.0
    taxa_rel.to_csv(os.path.join(args.out_dir, "taxa_rel_abund.tsv"), sep="\t", index=False)

    # Precompute ASV cosine distance matrix for tree-free evolutionary diversity
    asv_ids = df_merged["id"].tolist()
    Z_asv = np.stack([z_map[sid] for sid in asv_ids], axis=0)
    D_cos_asv = np.clip(1.0 - (Z_asv @ Z_asv.T), 0.0, 2.0)

    # 3. Alpha Diversity per sample
    alpha_rows = []
    P_asv = np.zeros((len(sample_cols), len(asv_ids)), dtype=np.float64)

    for idx_s, s in enumerate(sample_cols):
        t_cnt = taxa_counts[s].to_numpy(dtype=np.float64)
        a_cnt = df_merged[s].to_numpy(dtype=np.float64)
        tot_reads = float(a_cnt.sum())
        p_asv = a_cnt / tot_reads if tot_reads > 0 else np.zeros_like(a_cnt)
        P_asv[idx_s] = p_asv

        d0, d1, d2, evenness = hill_numbers(t_cnt)
        cov = chao_jost_coverage(a_cnt)
        mpd, mntd = embedding_alpha(p_asv, D_cos_asv)

        is_known = (taxa_counts["status"] == "Known").to_numpy()
        known_rich = int(np.sum(t_cnt[is_known] > 0))
        novel_rich = int(np.sum(t_cnt[~is_known] > 0))
        novel_read_share = float(t_cnt[~is_known].sum() / tot_reads) if tot_reads > 0 else 0.0

        alpha_rows.append({
            "sample": s,
            "total_reads": int(tot_reads),
            "chao_jost_coverage": round(cov, 4),
            "hill_0D_richness": round(d0, 2),
            "hill_1D_exp_shannon": round(d1, 2),
            "hill_2D_inv_simpson": round(d2, 2),
            "pielou_evenness": round(evenness, 4),
            "known_genera": known_rich,
            "novel_genera": novel_rich,
            "novel_read_share": round(novel_read_share, 4),
            "embedding_MPD": round(mpd, 4),
            "embedding_MNTD": round(mntd, 4),
        })

    df_alpha = pd.DataFrame(alpha_rows)
    df_alpha.to_csv(os.path.join(args.out_dir, "alpha_diversity.tsv"), sep="\t", index=False)

    # 4. Beta Diversity Matrices (if >= 2 samples)
    n_s = len(sample_cols)
    pcoa_var = [0.0, 0.0, 0.0]
    if n_s >= 2:
        X_taxa = taxa_counts[sample_cols].to_numpy(dtype=np.float64).T  # (n_s, n_taxa)

        # Bray-Curtis
        bc = squareform(pdist(X_taxa, metric="braycurtis"))
        pd.DataFrame(np.round(bc, 5), index=sample_cols, columns=sample_cols).to_csv(
            os.path.join(args.out_dir, "beta_bray_curtis.tsv"), sep="\t"
        )

        # Compositional Aitchison (CLR-Euclidean with 0.5 pseudocount)
        X_pseudo = X_taxa + 0.5
        log_X = np.log(X_pseudo)
        clr_X = log_X - log_X.mean(axis=1, keepdims=True)
        aitch = squareform(pdist(clr_X, metric="euclidean"))
        pd.DataFrame(np.round(aitch, 5), index=sample_cols, columns=sample_cols).to_csv(
            os.path.join(args.out_dir, "beta_aitchison.tsv"), sep="\t"
        )

        # PCoA on Aitchison
        df_pcoa, pcoa_var = compute_pcoa(aitch, sample_cols)
        df_pcoa.to_csv(os.path.join(args.out_dir, "pcoa_aitchison.tsv"), sep="\t", index=False)

        # Jaccard Partitioning: Total = Turnover (Replacement) + Nestedness (Richness Diff)
        pa = (X_taxa > 0).astype(np.int32)
        j_tot = np.zeros((n_s, n_s))
        j_rep = np.zeros((n_s, n_s))
        j_ric = np.zeros((n_s, n_s))
        for i in range(n_s):
            for j in range(i + 1, n_s):
                a = int(np.sum((pa[i] == 1) & (pa[j] == 1)))
                b = int(np.sum((pa[i] == 1) & (pa[j] == 0)))
                c = int(np.sum((pa[i] == 0) & (pa[j] == 1)))
                denom = a + b + c
                if denom > 0:
                    j_tot[i, j] = j_tot[j, i] = (b + c) / denom
                    j_rep[i, j] = j_rep[j, i] = (2.0 * min(b, c)) / denom
                    j_ric[i, j] = j_ric[j, i] = abs(b - c) / denom

        pd.DataFrame(np.round(j_tot, 5), index=sample_cols, columns=sample_cols).to_csv(
            os.path.join(args.out_dir, "beta_jaccard_total.tsv"), sep="\t"
        )
        pd.DataFrame(np.round(j_rep, 5), index=sample_cols, columns=sample_cols).to_csv(
            os.path.join(args.out_dir, "beta_jaccard_turnover.tsv"), sep="\t"
        )
        pd.DataFrame(np.round(j_ric, 5), index=sample_cols, columns=sample_cols).to_csv(
            os.path.join(args.out_dir, "beta_jaccard_nestedness.tsv"), sep="\t"
        )

        # Tree-Free Evolutionary Beta Diversity: Embedding Energy Distance
        # E(p, q) = sqrt(max(2 p^T D q - p^T D p - q^T D q, 0))
        M = P_asv @ D_cos_asv @ P_asv.T
        diag = np.diag(M)
        E2 = np.clip(2.0 * M - diag[:, None] - diag[None, :], 0.0, None)
        emb_beta = np.sqrt(E2)
        np.fill_diagonal(emb_beta, 0.0)
        pd.DataFrame(np.round(emb_beta, 5), index=sample_cols, columns=sample_cols).to_csv(
            os.path.join(args.out_dir, "beta_embedding_energy.tsv"), sep="\t"
        )

    # 5. Structured JSON Summary for Main Software UI/API
    summary = {
        "parameters": {"tau": args.tau, "cluster_dist": args.cluster_dist},
        "overview": {
            "total_samples": n_s,
            "total_asvs": len(df_assign),
            "known_asvs": n_known_asvs,
            "novel_asvs": n_novel_asvs,
            "putative_novel_genera": n_novel_clusters,
            "mean_chao_jost_coverage": round(float(df_alpha["chao_jost_coverage"].mean()), 4),
            "mean_hill_1D": round(float(df_alpha["hill_1D_exp_shannon"].mean()), 2),
            "mean_novel_read_share": round(float(df_alpha["novel_read_share"].mean()), 4),
            "pcoa_aitchison_var_explained_pct": pcoa_var,
        },
        "samples": alpha_rows,
    }
    with open(os.path.join(args.out_dir, "report_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== ALPHA DIVERSITY SUMMARY ===")
    print(df_alpha.to_string(index=False))
    print(f"\n[DONE] Saved all SOTA biodiversity tables & report_summary.json -> {args.out_dir}")


if __name__ == "__main__":
    main()
