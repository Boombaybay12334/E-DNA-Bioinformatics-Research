#!/usr/bin/env python3
"""
Standalone Raw-RiNALMo 1-NN Reference Similarity Gate.
- Computes L2-normalized masked max-pooled 1280-d embeddings directly from rinalmo_giga_raw.h5.
- Caches ref.fasta raw max-pooled bank once (--ref-cache).
- Combines trained 3-head PR2 predictions with frozen raw-RiNALMo 1-NN similarity.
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
    decode_batch_3head_knn,
    load_ref_taxonomy,
    load_tabular,
    read_fasta,
)


def masked_max_norm(x_pad: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # x_pad: (B, L, 1280), mask: (B, L)
    x_f = x_pad.float().masked_fill(~mask.unsqueeze(-1), -1e4)
    pooled = x_f.max(dim=1).values
    return F.normalize(pooled, p=2, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--tab", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref-cache", required=True)
    ap.add_argument("--out-pred", required=True)
    ap.add_argument("--knn-power", type=float, default=1.0)
    ap.add_argument("--pure-knn", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    orders, families, genera = ckpt["orders"], ckpt["families"], ckpt["genera"]

    scaler = StandardScaler()
    scaler.mean_ = ckpt["scaler_mean"]
    scaler.scale_ = ckpt["scaler_scale"]

    ref_ids, _ = read_fasta(os.path.join(args.split_dir, "ref.fasta"))
    qry_ids, _ = read_fasta(os.path.join(args.split_dir, "query.fasta"))
    ref_tax = load_ref_taxonomy(os.path.join(args.split_dir, "ref.tax.tsv"))
    tab_dict = load_tabular(args.tab)

    # 1. Load or build raw max-pooled reference bank (no model forward needed)
    if os.path.exists(args.ref_cache):
        print(f"[INFO] Loading cached raw-RiNALMo bank: {args.ref_cache}")
        ref_raw = torch.load(args.ref_cache, map_location=device, weights_only=True).float()
    else:
        print(f"[INFO] Extracting raw max-pooled 1280-d embeddings for {len(ref_ids)} refs...")
        dummy_tab = np.zeros((len(ref_ids), len(TAB_COLS)), dtype=np.float32)
        ref_ds = H5SequenceDataset(args.h5, ref_ids, dummy_tab, labels=None)
        ref_loader = DataLoader(
            ref_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_infer, pin_memory=True,
        )
        chunks = []
        for _sids, x_pad, mask, _tab in tqdm(ref_loader, desc="Raw Ref Bank"):
            x_pad = x_pad.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            chunks.append(masked_max_norm(x_pad, mask).cpu())
        ref_raw_cpu = torch.cat(chunks, dim=0)
        os.makedirs(os.path.dirname(os.path.abspath(args.ref_cache)), exist_ok=True)
        torch.save(ref_raw_cpu.half(), args.ref_cache)
        print(f"[INFO] Saved raw bank {tuple(ref_raw_cpu.shape)} -> {args.ref_cache}")
        ref_raw = ref_raw_cpu.to(device)

    ref_raw_T = ref_raw.T.contiguous()  # (1280, N_ref)

    # 2. Load trained model for 3-head predictions
    model = RiNALMoHierAttn(
        in_dim=1280, tab_dim=len(TAB_COLS),
        n_order=len(orders), n_family=len(families), n_genus=len(genera),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prefix_to_orders, order_children, order_to_fams, fam_to_genera = build_3head_tree(
        ref_tax, orders, families, genera
    )

    T_qry_s = scaler.transform(np.array([tab_dict[i] for i in qry_ids], dtype=np.float32))
    qry_ds = H5SequenceDataset(args.h5, qry_ids, T_qry_s, labels=None)
    qry_loader = DataLoader(
        qry_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_infer, pin_memory=True,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_pred)), exist_ok=True)
    with open(args.out_pred, "w") as out_f:
        out_f.write("id\tlineage\tconf\n")
        with torch.no_grad():
            for sids, x_pad, mask, tab in tqdm(qry_loader, desc="Raw 1-NN"):
                x_pad = x_pad.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)

                q_raw = masked_max_norm(x_pad, mask)
                max_sim = (q_raw @ ref_raw_T).max(dim=-1).values.cpu().numpy()

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lo, lf, lg = model(x_pad, mask, tab)
                po = F.softmax(lo.float(), dim=-1).cpu().numpy()
                pf = F.softmax(lf.float(), dim=-1).cpu().numpy()
                pg = F.softmax(lg.float(), dim=-1).cpu().numpy()

                decoded = decode_batch_3head_knn(
                    po, pf, pg, max_sim,
                    prefix_to_orders, order_children, order_to_fams, fam_to_genera,
                    knn_power=args.knn_power,
                    pure_knn=args.pure_knn,
                )
                for sid, (lin_str, conf_str) in zip(sids, decoded):
                    out_f.write(f"{sid}\t{lin_str}\t{conf_str}\n")

    print(f"[DONE] Saved -> {args.out_pred}")


if __name__ == "__main__":
    main()
