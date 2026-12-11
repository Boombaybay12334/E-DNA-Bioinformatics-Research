#!/usr/bin/env python3
"""
Standalone Multi-Seed Ensemble + 1-NN Reference Similarity Gate Evaluator.
- Loads N RiNALMo-HierAttn checkpoints trained on the same split.
- Caches each checkpoint's L2-normalized 512-d z_genus ref bank once.
- Averages (po, pf, pg) probabilities and 1-NN cosine similarities across all models.
- Decodes multiple --knn-powers in a single pass.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--tab", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of .pt checkpoints")
    ap.add_argument("--ref-caches", nargs="+", required=True, help="Matching list of .pt ref bank paths")
    ap.add_argument("--knn-powers", nargs="+", type=float, default=[0.0, 1.0, 2.0, 3.0])
    ap.add_argument("--out-prefix", required=True, help="Output prefix, e.g. .../pred_rinalmo_v2_ens3_knn")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    assert len(args.ckpts) == len(args.ref_caches), "--ckpts and --ref-caches must match in length"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_models = len(args.ckpts)

    ref_ids, _ = read_fasta(os.path.join(args.split_dir, "ref.fasta"))
    qry_ids, _ = read_fasta(os.path.join(args.split_dir, "query.fasta"))
    ref_tax = load_ref_taxonomy(os.path.join(args.split_dir, "ref.tax.tsv"))
    tab_dict = load_tabular(args.tab)

    T_ref_raw = np.array([tab_dict[i] for i in ref_ids], dtype=np.float32)
    T_qry_raw = np.array([tab_dict[i] for i in qry_ids], dtype=np.float32)

    po_sum = pf_sum = pg_sum = ksim_sum = None
    orders = families = genera = None

    for idx, (ckpt_path, cache_path) in enumerate(zip(args.ckpts, args.ref_caches), 1):
        print(f"\n[INFO] Model {idx}/{n_models}: {os.path.basename(ckpt_path)}")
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
            in_dim=1280, tab_dim=len(TAB_COLS),
            n_order=len(orders), n_family=len(families), n_genus=len(genera),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        captured_z = {}
        handle = model.proj_genus.register_forward_hook(
            lambda _m, _i, out: captured_z.__setitem__("z", out)
        )

        # 1. Reference bank (load or build once)
        if os.path.exists(cache_path):
            print(f"[INFO] Loading cached ref bank: {os.path.basename(cache_path)}")
            ref_z = torch.load(cache_path, map_location=device, weights_only=True).float()
        else:
            print(f"[INFO] Building ref bank ({len(ref_ids)} seqs) -> {os.path.basename(cache_path)}")
            ref_ds = H5SequenceDataset(args.h5, ref_ids, scaler.transform(T_ref_raw), labels=None)
            ref_loader = DataLoader(
                ref_ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, collate_fn=collate_infer, pin_memory=True,
            )
            chunks = []
            with torch.no_grad():
                for _sids, x_pad, mask, tab in tqdm(ref_loader, desc=f"Ref Bank M{idx}"):
                    x_pad = x_pad.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    tab = tab.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        _ = model(x_pad, mask, tab)
                    chunks.append(F.normalize(captured_z["z"].float(), p=2, dim=-1).cpu())
            ref_z_cpu = torch.cat(chunks, dim=0)
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            torch.save(ref_z_cpu.half(), cache_path)
            ref_z = ref_z_cpu.to(device)

        ref_z_T = ref_z.T.contiguous()

        # 2. Query probabilities + 1-NN similarity
        qry_ds = H5SequenceDataset(args.h5, qry_ids, scaler.transform(T_qry_raw), labels=None)
        qry_loader = DataLoader(
            qry_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_infer, pin_memory=True,
        )

        offset = 0
        with torch.no_grad():
            for _sids, x_pad, mask, tab in tqdm(qry_loader, desc=f"Query M{idx}"):
                bsz = x_pad.size(0)
                x_pad = x_pad.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lo, lf, lg = model(x_pad, mask, tab)
                z_q = F.normalize(captured_z["z"].float(), p=2, dim=-1)
                max_sim = (z_q @ ref_z_T).max(dim=-1).values.cpu().numpy()

                po_sum[offset : offset + bsz] += F.softmax(lo.float(), dim=-1).cpu().numpy()
                pf_sum[offset : offset + bsz] += F.softmax(lf.float(), dim=-1).cpu().numpy()
                pg_sum[offset : offset + bsz] += F.softmax(lg.float(), dim=-1).cpu().numpy()
                ksim_sum[offset : offset + bsz] += max_sim
                offset += bsz

        handle.remove()
        del model, ref_z, ref_z_T
        torch.cuda.empty_cache()

    po_avg = po_sum / n_models
    pf_avg = pf_sum / n_models
    pg_avg = pg_sum / n_models
    ksim_avg = ksim_sum / n_models

    prefix_to_orders, order_children, order_to_fams, fam_to_genera = build_3head_tree(
        ref_tax, orders, families, genera
    )

    for p in args.knn_powers:
        out_path = f"{args.out_prefix}_p{p}.tsv"
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        decoded = decode_batch_3head_knn(
            po_avg, pf_avg, pg_avg, ksim_avg,
            prefix_to_orders, order_children, order_to_fams, fam_to_genera,
            knn_power=p, pure_knn=False,
        )
        with open(out_path, "w") as out_f:
            out_f.write("id\tlineage\tconf\n")
            for sid, (lin_str, conf_str) in zip(qry_ids, decoded):
                out_f.write(f"{sid}\t{lin_str}\t{conf_str}\n")
        print(f"[DONE] Saved -> {out_path}")


if __name__ == "__main__":
    main()
