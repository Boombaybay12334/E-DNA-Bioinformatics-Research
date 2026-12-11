#!/usr/bin/env python3
"""
Inspect raw RiNALMo-giga token embeddings and benchmark pooling strategies
on a dev split (known-genus accuracy + novel-genus AUROC via cosine similarity).
"""
import argparse
import csv
import os
import sys

import h5py
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rinalmo_hier_attn.io import read_fasta


def load_ref_genus(path):
    """ref.tax.tsv has no header: <id>\t<9-rank semicolon lineage> (Genus = index 7)."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sid, lineage = line.split("\t", 1)
            out[sid] = lineage.split(";")[7]
    return out


def load_truth_genus(path):
    """truth.tsv has header: id, lineage, group, holdout_rank, target_depth."""
    genus_map, known_map = {}, {}
    with open(path) as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            sid = row["id"]
            genus_map[sid] = row["lineage"].split(";")[7]
            known_map[sid] = (row["group"] == "known")
    return genus_map, known_map


def load_tabular(path):
    out = {}
    with open(path) as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            out[row["id"]] = row
    return out


def l2_norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def pool_strategies(h5_file, ids):
    """Compute 4 pooled views in one pass over the requested IDs."""
    mean_list, max_list, seg3_list = [], [], []
    norm_5, norm_mid, norm_3 = [], [], []

    for sid in ids:
        arr = h5_file[sid][:].astype(np.float32)  # (L, D)
        L = arr.shape[0]
        t1, t2 = max(1, L // 3), max(2, (2 * L) // 3)

        p5, pm, p3 = arr[:t1], arr[t1:t2], arr[t2:]
        norm_5.append(np.linalg.norm(p5, axis=1).mean())
        norm_mid.append(np.linalg.norm(pm, axis=1).mean())
        norm_3.append(np.linalg.norm(p3, axis=1).mean())

        m = arr.mean(axis=0)
        mx = arr.max(axis=0)
        s3 = np.concatenate([p5.mean(axis=0), pm.mean(axis=0), p3.mean(axis=0)])

        mean_list.append(m)
        max_list.append(mx)
        seg3_list.append(s3)

    print(
        f"[POS PROFILE] Avg token L2 norm -> "
        f"5'-anchor: {np.mean(norm_5):.3f} | "
        f"Mid (E23 core): {np.mean(norm_mid):.3f} | "
        f"3'-anchor: {np.mean(norm_3):.3f}"
    )

    X_mean = np.vstack(mean_list)
    X_max = np.vstack(max_list)
    X_mean_max = np.concatenate([X_mean, X_max], axis=1)
    X_seg3 = np.vstack(seg3_list)

    return {
        "mean (1280d)": X_mean,
        "max (1280d)": X_max,
        "mean+max (2560d)": X_mean_max,
        "3-seg mean (3840d)": X_seg3,
    }


def eval_view(name, X_ref, y_ref, X_qry, y_qry, known_mask, ref_genera):
    X_ref_n = l2_norm(X_ref)
    X_qry_n = l2_norm(X_qry)

    genera = sorted(ref_genera)
    g2i = {g: i for i, g in enumerate(genera)}
    centroids = np.zeros((len(genera), X_ref.shape[1]), dtype=np.float32)
    counts = np.zeros(len(genera), dtype=np.float32)

    for vec, g in zip(X_ref_n, y_ref):
        idx = g2i[g]
        centroids[idx] += vec
        counts[idx] += 1
    centroids = l2_norm(centroids / counts[:, None])

    sims = X_qry_n @ centroids.T
    best_idx = sims.argmax(axis=1)
    best_sim = sims.max(axis=1)
    preds = [genera[i] for i in best_idx]

    known_acc = np.mean([p == t for p, t, k in zip(preds, y_qry, known_mask) if k])
    novel_auroc = roc_auc_score(known_mask.astype(int), best_sim)
    print(f"  {name:22s} | Known Genus Acc: {known_acc:.4f} | Known-vs-Novel AUROC: {novel_auroc:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--tab", required=True)
    ap.add_argument("--split-dir", required=True)
    args = ap.parse_args()

    ref_ids, _ = read_fasta(os.path.join(args.split_dir, "ref.fasta"))
    qry_ids, _ = read_fasta(os.path.join(args.split_dir, "query.fasta"))
    ref_genus_map = load_ref_genus(os.path.join(args.split_dir, "ref.tax.tsv"))
    qry_genus_map, qry_known_map = load_truth_genus(os.path.join(args.split_dir, "truth.tsv"))

    y_ref = [ref_genus_map[i] for i in ref_ids]
    y_qry = [qry_genus_map[i] for i in qry_ids]
    ref_genera = set(y_ref)
    known_mask = np.array([qry_known_map[i] for i in qry_ids])

    print(f"[INFO] Split: {args.split_dir}")
    print(f"[INFO] Ref: {len(ref_ids)} seqs ({len(ref_genera)} genera) | Query: {len(qry_ids)} ({known_mask.sum()} known, {(~known_mask).sum()} novel)")

    tab_dict = load_tabular(args.tab)
    tab_cols = ["seq_len", "gc_global", "gc_skew", "at_skew", "gc_5prime", "gc_mid", "gc_3prime", "dinuc_entropy"]
    T_ref = np.array([[float(tab_dict[i][c]) for c in tab_cols] for i in ref_ids], dtype=np.float32)
    T_qry = np.array([[float(tab_dict[i][c]) for c in tab_cols] for i in qry_ids], dtype=np.float32)
    scaler = StandardScaler().fit(T_ref)
    T_ref_s = scaler.transform(T_ref)
    T_qry_s = scaler.transform(T_qry)

    with h5py.File(args.h5, "r") as hf:
        print("[INFO] Pooling reference sequences...")
        ref_views = pool_strategies(hf, ref_ids)
        print("[INFO] Pooling query sequences...")
        qry_views = pool_strategies(hf, qry_ids)

    print("\n--- Zero-Shot Centroid Benchmark (No Training Yet) ---")
    for name in ref_views:
        eval_view(name, ref_views[name], y_ref, qry_views[name], y_qry, known_mask, ref_genera)

    eval_view("8 tabular only", T_ref_s, y_ref, T_qry_s, y_qry, known_mask, ref_genera)


if __name__ == "__main__":
    main()
