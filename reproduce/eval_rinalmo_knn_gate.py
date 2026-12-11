#!/usr/bin/env python3
"""
Standalone 1-NN Reference Similarity Gate evaluator for RiNALMo-HierAttn checkpoints.
- Zero modifications to train_rinalmo_hier_attn.py or existing predictions.
- Extracts L2-normalized 512-d z_genus embeddings for ref.fasta (cached to disk).
- Computes exact GPU 1-NN cosine similarity between each query and all reference seqs.
- Applies 3-head PR2 tree decoding with 1-NN similarity gating at Genus.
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
    load_ref_taxonomy,
    load_tabular,
    read_fasta,
)


def decode_batch_3head_knn(
    po_np, pf_np, pg_np, knn_sim_np,
    prefix_to_orders, order_children, order_to_fams, fam_to_genera,
    knn_power: float = 1.0,
    pure_knn: bool = False,
):
    B = po_np.shape[0]
    root_domains = list(prefix_to_orders[0].keys())
    results = []

    for i in range(B):
        po = po_np[i]
        pf = pf_np[i]
        pg = pg_np[i]
        ksim = max(0.0, min(1.0, float(knn_sim_np[i])))

        # 1. Domain -> Order (ranks 0..5) via head_order
        best_pref = None
        best_conf = -1.0
        for dom in root_domains:
            c = float(po[prefix_to_orders[0][dom]].sum())
            if c > best_conf:
                best_conf = c
                best_pref = dom

        confs = [best_conf]
        cur_pref = best_pref
        for r in range(5):
            best_child = None
            best_c = -1.0
            for child in order_children[r][cur_pref]:
                c = float(po[prefix_to_orders[r + 1][child]].sum())
                if c > best_c:
                    best_c = c
                    best_child = child
            cur_pref = best_child
            confs.append(min(confs[-1], best_c))

        # 2. Family (rank 6) via head_family restricted to chosen Order
        best_fam_pref = None
        best_fam_c = -1.0
        for fam_pref, f_idx in order_to_fams[cur_pref]:
            c = float(pf[f_idx])
            if c > best_fam_c:
                best_fam_c = c
                best_fam_pref = fam_pref
        confs.append(min(confs[-1], best_fam_c))

        # 3. Genus (rank 7) via head_genus restricted to chosen Family + 1-NN gate
        best_gen_pref = None
        best_gen_pg = -1.0
        for gen_pref, g_idx in fam_to_genera[best_fam_pref]:
            p = float(pg[g_idx])
            if p > best_gen_pg:
                best_gen_pg = p
                best_gen_pref = gen_pref

        if pure_knn:
            gen_conf = ksim
        else:
            gate = (ksim ** knn_power) if knn_power > 0 else 1.0
            gen_conf = best_gen_pg * gate

        confs.append(min(confs[-1], gen_conf))
        results.append((";".join(best_gen_pref), ";".join(f"{c:.3f}" for c in confs)))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--tab", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref-cache", required=True, help="Path to cache/load ref z_genus embeddings (.pt)")
    ap.add_argument("--out-pred", required=True)
    ap.add_argument("--knn-power", type=float, default=1.0, help="Exponent on 1-NN ref similarity gate")
    ap.add_argument("--pure-knn", action="store_true", help="Use raw 1-NN ref similarity as genus confidence")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Loading checkpoint: {args.ckpt}")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    orders = ckpt["orders"]
    families = ckpt["families"]
    genera = ckpt["genera"]

    scaler = StandardScaler()
    scaler.mean_ = ckpt["scaler_mean"]
    scaler.scale_ = ckpt["scaler_scale"]

    ref_ids, _ = read_fasta(os.path.join(args.split_dir, "ref.fasta"))
    qry_ids, _ = read_fasta(os.path.join(args.split_dir, "query.fasta"))
    ref_tax = load_ref_taxonomy(os.path.join(args.split_dir, "ref.tax.tsv"))
    tab_dict = load_tabular(args.tab)

    model = RiNALMoHierAttn(
        in_dim=1280,
        tab_dim=len(TAB_COLS),
        n_order=len(orders),
        n_family=len(families),
        n_genus=len(genera),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Capture 512-d z_genus via forward hook without modifying model code
    captured_z = {}

    def hook_fn(_module, _inp, out):
        captured_z["z_genus"] = out

    handle = model.proj_genus.register_forward_hook(hook_fn)

    # Step 1: Load or build L2-normalized reference embedding bank
    if os.path.exists(args.ref_cache):
        print(f"[INFO] Loading cached reference embeddings: {args.ref_cache}")
        ref_z = torch.load(args.ref_cache, map_location=device, weights_only=True).float()
    else:
        print(f"[INFO] Extracting z_genus for {len(ref_ids)} reference sequences (one-time)...")
        T_ref_s = scaler.transform(np.array([tab_dict[i] for i in ref_ids], dtype=np.float32))
        ref_ds = H5SequenceDataset(args.h5, ref_ids, T_ref_s, labels=None)
        ref_loader = DataLoader(
            ref_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_infer, pin_memory=True,
        )
        chunks = []
        with torch.no_grad():
            for _sids, x_pad, mask, tab in tqdm(ref_loader, desc="Ref Bank"):
                x_pad = x_pad.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    _ = model(x_pad, mask, tab)
                z = F.normalize(captured_z["z_genus"].float(), p=2, dim=-1)
                chunks.append(z.cpu())
        ref_z_cpu = torch.cat(chunks, dim=0)
        os.makedirs(os.path.dirname(os.path.abspath(args.ref_cache)), exist_ok=True)
        torch.save(ref_z_cpu.half(), args.ref_cache)
        print(f"[INFO] Saved reference bank {tuple(ref_z_cpu.shape)} -> {args.ref_cache}")
        ref_z = ref_z_cpu.to(device)

    ref_z_T = ref_z.T.contiguous()  # (512, N_ref)

    # Step 2: Query inference + exact 1-NN cosine similarity
    print(
        f"[INFO] Scoring {len(qry_ids)} queries "
        f"(mode={'pure_knn' if args.pure_knn else f'knn_power={args.knn_power}'})..."
    )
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
            for sids, x_pad, mask, tab in tqdm(qry_loader, desc="Query 1-NN"):
                x_pad = x_pad.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lo, lf, lg = model(x_pad, mask, tab)
                z_q = F.normalize(captured_z["z_genus"].float(), p=2, dim=-1)
                max_sim = (z_q @ ref_z_T).max(dim=-1).values.cpu().numpy()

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

    handle.remove()
    print(f"[DONE] Saved predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
