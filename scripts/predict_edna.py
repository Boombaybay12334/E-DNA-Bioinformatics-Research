#!/usr/bin/env python3
"""
Production eDNA Inference & Embedding Extraction (Layer 2).
Runs N RiNALMo-HierAttn checkpoints + cached ref banks on any query FASTA,
outputs a full per-rank taxonomy TSV (with 1-NN similarity gate) and
L2-normalized concatenated ensemble z_genus embeddings for dark-taxa clustering.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rinalmo_hier_attn import (
    TAB_COLS,
    H5SequenceDataset,
    RiNALMoHierAttn,
    build_3head_tree,
    collate_infer,
    compute_1nn_cosine_similarity,
    decode_batch_3head_knn,
    load_ref_taxonomy,
    load_tabular,
    read_fasta,
)

RANKS = [
    "Domain",
    "Supergroup",
    "Division",
    "Subdivision",
    "Class",
    "Order",
    "Family",
    "Genus",
]


def main():
    ap = argparse.ArgumentParser(description="Production eDNA Ensemble Inference")
    ap.add_argument("--fasta", required=True, help="Query ASVs FASTA")
    ap.add_argument("--h5", required=True, help="Query RiNALMo raw FP16 .h5")
    ap.add_argument("--tab", required=True, help="Query 8 tabular features .tsv")
    ap.add_argument("--ref-tax", required=True, help="Filtered ref.tax.tsv from model bundle")
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of .pt checkpoints")
    ap.add_argument("--ref-caches", nargs="+", required=True, help="Matching list of .pt ref bank caches")
    ap.add_argument("--knn-power", type=float, default=2.0, help="1-NN similarity gate power")
    ap.add_argument("--out-pred", required=True, help="Output predictions .tsv")
    ap.add_argument("--out-emb", required=True, help="Output consensus query_z_genus .pt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    assert len(args.ckpts) == len(args.ref_caches), "--ckpts and --ref-caches must match in length"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_models = len(args.ckpts)

    qry_ids, _ = read_fasta(args.fasta)
    ref_tax = load_ref_taxonomy(args.ref_tax)
    tab_dict = load_tabular(args.tab)
    T_qry_raw = np.array([tab_dict[i] for i in qry_ids], dtype=np.float32)

    po_sum = pf_sum = pg_sum = ksim_sum = None
    orders = families = genera = None
    z_all_models = []

    for idx, (ckpt_path, cache_path) in enumerate(zip(args.ckpts, args.ref_caches), 1):
        print(f"[INFO] Model {idx}/{n_models}: {os.path.basename(ckpt_path)}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if orders is None:
            orders, families, genera = ckpt["orders"], ckpt["families"], ckpt["genera"]
            po_sum = np.zeros((len(qry_ids), len(orders)), dtype=np.float32)
            pf_sum = np.zeros((len(qry_ids), len(families)), dtype=np.float32)
            pg_sum = np.zeros((len(qry_ids), len(genera)), dtype=np.float32)
            ksim_sum = np.zeros(len(qry_ids), dtype=np.float32)

        scaler = StandardScaler()
        scaler.mean_ = ckpt["scaler_mean"]
        scaler.scale_ = ckpt["scaler_scale"]

        model = RiNALMoHierAttn(
            in_dim=1280,
            tab_dim=len(TAB_COLS),
            n_order=len(orders),
            n_family=len(families),
            n_genus=len(genera),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        ref_z = torch.load(cache_path, map_location=device, weights_only=True).float()
        ref_z_T = ref_z.T.contiguous()

        qry_ds = H5SequenceDataset(args.h5, qry_ids, scaler.transform(T_qry_raw), labels=None)
        qry_loader = DataLoader(
            qry_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_infer,
            pin_memory=True,
        )

        z_chunks = []
        offset = 0
        with torch.no_grad():
            for _sids, x_pad, mask, tab in tqdm(qry_loader, desc=f"Infer M{idx}"):
                bsz = x_pad.size(0)
                x_pad = x_pad.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lo, lf, lg, z_genus_raw = model(x_pad, mask, tab, return_z_genus=True)
                z_q = F.normalize(z_genus_raw.float(), p=2, dim=-1)
                max_sim = compute_1nn_cosine_similarity(z_q, ref_z_T).cpu().numpy()

                z_chunks.append(z_q.cpu())
                po_sum[offset : offset + bsz] += F.softmax(lo.float(), dim=-1).cpu().numpy()
                pf_sum[offset : offset + bsz] += F.softmax(lf.float(), dim=-1).cpu().numpy()
                pg_sum[offset : offset + bsz] += F.softmax(lg.float(), dim=-1).cpu().numpy()
                ksim_sum[offset : offset + bsz] += max_sim
                offset += bsz

        z_all_models.append(torch.cat(z_chunks, dim=0))
        del model, ref_z, ref_z_T
        torch.cuda.empty_cache()

    # Save L2-normalized concatenated ensemble z_genus embeddings
    z_concat = F.normalize(torch.cat(z_all_models, dim=-1), p=2, dim=-1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_emb)), exist_ok=True)
    torch.save({"ids": qry_ids, "z_genus": z_concat.half()}, args.out_emb)
    print(f"[DONE] Saved ensemble z_genus {tuple(z_concat.shape)} -> {args.out_emb}")

    # Decode 3-head PR2 tree with 1-NN similarity gate
    po_avg = po_sum / n_models
    pf_avg = pf_sum / n_models
    pg_avg = pg_sum / n_models
    ksim_avg = ksim_sum / n_models

    prefix_to_orders, order_children, order_to_fams, fam_to_genera = build_3head_tree(
        ref_tax, orders, families, genera
    )
    decoded = decode_batch_3head_knn(
        po_avg,
        pf_avg,
        pg_avg,
        ksim_avg,
        prefix_to_orders,
        order_children,
        order_to_fams,
        fam_to_genera,
        knn_power=args.knn_power,
        pure_knn=False,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_pred)), exist_ok=True)
    header = ["id", "lineage", "conf", "knn_1nn_sim"] + RANKS + [f"{r}_conf" for r in RANKS]
    with open(args.out_pred, "w") as out_f:
        out_f.write("\t".join(header) + "\n")
        for sid, (lin_str, conf_str), ksim in zip(qry_ids, decoded, ksim_avg):
            lin_parts = lin_str.split(";")
            conf_parts = conf_str.split(";")
            row = [sid, lin_str, conf_str, f"{ksim:.5f}"] + lin_parts + conf_parts
            out_f.write("\t".join(row) + "\n")

    print(f"[DONE] Saved predictions ({len(qry_ids)} seqs) -> {args.out_pred}")


if __name__ == "__main__":
    main()
