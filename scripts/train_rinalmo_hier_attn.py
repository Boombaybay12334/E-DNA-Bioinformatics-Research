#!/usr/bin/env python3
"""
Train RiNALMo-HierAttn (v2):
- Multi-Scale 1D Conv (k=3 + k=9) + 3-Tier Rank-Specific Light Attention
- Tabular Fusion + Cosine Classifiers (temperature capped at 30.0)
- FAMO (Fast Adaptive Multitask Optimization, Liu et al., NeurIPS 2023)
- Auto-checkpointing (.pt) + --eval-only fast inference mode
- 3-Head Hierarchical PR2 Tree Decoding + Cosine-Gated Novelty Confidence
"""
import argparse
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rinalmo_hier_attn import (
    FAMO,
    TAB_COLS,
    H5SequenceDataset,
    RiNALMoHierAttn,
    build_3head_tree,
    collate_infer,
    collate_train,
    decode_batch_3head,
    load_ref_taxonomy,
    load_tabular,
    read_fasta,
    set_seed,
)


def main():
    ap = argparse.ArgumentParser(description="Train or evaluate RiNALMo-HierAttn on a PR2 split.")
    ap.add_argument("--h5", required=True, help="Raw FP16 RiNALMo HDF5 file")
    ap.add_argument("--tab", required=True, help="8-feature tabular TSV")
    ap.add_argument("--split-dir", required=True, help="Directory with ref.fasta, ref.tax.tsv, query.fasta")
    ap.add_argument("--out-pred", required=True, help="Output predictions TSV")
    ap.add_argument("--ckpt", required=True, help="Path to save/load best checkpoint (.pt)")
    ap.add_argument("--eval-only", action="store_true", help="Skip training and run inference from --ckpt")
    ap.add_argument("--cos-power", type=float, default=1.0, help="Cosine gate exponent for genus conf (0=off)")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Effective batch size: {args.batch_size * args.grad_accum}")

    ref_ids, _ = read_fasta(os.path.join(args.split_dir, "ref.fasta"))
    qry_ids, _ = read_fasta(os.path.join(args.split_dir, "query.fasta"))
    ref_tax = load_ref_taxonomy(os.path.join(args.split_dir, "ref.tax.tsv"))
    tab_dict = load_tabular(args.tab)

    if args.eval_only:
        print(f"[INFO] Loading checkpoint for eval-only: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        orders = ckpt["orders"]
        families = ckpt["families"]
        genera = ckpt["genera"]
        scaler = StandardScaler()
        scaler.mean_ = ckpt["scaler_mean"]
        scaler.scale_ = ckpt["scaler_scale"]
        T_qry_s = scaler.transform(np.array([tab_dict[i] for i in qry_ids], dtype=np.float32))

        model = RiNALMoHierAttn(
            in_dim=1280,
            tab_dim=len(TAB_COLS),
            n_order=len(orders),
            n_family=len(families),
            n_genus=len(genera),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
    else:
        orders = sorted({ref_tax[i][5] for i in ref_ids})
        families = sorted({ref_tax[i][6] for i in ref_ids})
        genera = sorted({ref_tax[i][7] for i in ref_ids})
        o2i = {k: i for i, k in enumerate(orders)}
        f2i = {k: i for i, k in enumerate(families)}
        g2i = {k: i for i, k in enumerate(genera)}

        print(
            f"[INFO] Ref: {len(ref_ids)} seqs | Orders: {len(orders)} | "
            f"Families: {len(families)} | Genera: {len(genera)} | Query: {len(qry_ids)}"
        )

        T_ref = np.array([tab_dict[i] for i in ref_ids], dtype=np.float32)
        T_qry = np.array([tab_dict[i] for i in qry_ids], dtype=np.float32)
        scaler = StandardScaler().fit(T_ref)
        T_ref_s = scaler.transform(T_ref)
        T_qry_s = scaler.transform(T_qry)

        genus_to_indices = defaultdict(list)
        for idx, sid in enumerate(ref_ids):
            genus_to_indices[ref_tax[sid][7]].append(idx)

        val_idx, train_idx = [], []
        rng = random.Random(args.seed)
        for _g, idxs in genus_to_indices.items():
            if args.val_frac > 0 and len(idxs) >= 2:
                rng.shuffle(idxs)
                n_val = min(len(idxs) - 1, max(1, int(round(len(idxs) * args.val_frac))))
                val_idx.extend(idxs[:n_val])
                train_idx.extend(idxs[n_val:])
            else:
                train_idx.extend(idxs)

        print(f"[INFO] Train seqs: {len(train_idx)} | Internal Val seqs: {len(val_idx)}")

        def make_labels(indices):
            return (
                [o2i[ref_tax[ref_ids[i]][5]] for i in indices],
                [f2i[ref_tax[ref_ids[i]][6]] for i in indices],
                [g2i[ref_tax[ref_ids[i]][7]] for i in indices],
            )

        train_ds = H5SequenceDataset(
            args.h5, [ref_ids[i] for i in train_idx], T_ref_s[train_idx], make_labels(train_idx)
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_train,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
        )

        val_loader = None
        if len(val_idx) > 0:
            val_ds = H5SequenceDataset(
                args.h5, [ref_ids[i] for i in val_idx], T_ref_s[val_idx], make_labels(val_idx)
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=collate_train,
                pin_memory=True,
                persistent_workers=(args.num_workers > 0),
            )

        model = RiNALMoHierAttn(
            in_dim=1280,
            tab_dim=len(TAB_COLS),
            n_order=len(orders),
            n_family=len(families),
            n_genus=len(genera),
        ).to(device)
        print(
            f"[INFO] Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M"
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        famo = FAMO(n_tasks=3, device=device)
        grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
        best_val_acc = -1.0
        t0 = time.time()

        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            tr_loss = 0.0
            n_batches = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs}", leave=False)
            for step, (x_pad, mask, tab, y_o, y_f, y_g) in enumerate(pbar, 1):
                x_pad = x_pad.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)
                y_o = y_o.to(device, non_blocking=True)
                y_f = y_f.to(device, non_blocking=True)
                y_g = y_g.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lo, lf, lg = model(x_pad, mask, tab)
                    losses = torch.stack([criterion(lo, y_o), criterion(lf, y_f), criterion(lg, y_g)])
                    loss = famo.get_weighted_loss(losses)
                    loss_scaled = loss / args.grad_accum

                grad_scaler.scale(loss_scaled).backward()

                if step % args.grad_accum == 0 or step == len(train_loader):
                    grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            lo2, lf2, lg2 = model(x_pad, mask, tab)
                            curr_losses = torch.stack(
                                [criterion(lo2, y_o), criterion(lf2, y_f), criterion(lg2, y_g)]
                            )
                    famo.update(curr_losses)

                tr_loss += losses.sum().item()
                n_batches += 1

            scheduler.step()
            tr_loss /= max(1, n_batches)

            val_str = ""
            if val_loader is not None:
                model.eval()
                c_o = c_f = c_g = total = 0
                with torch.no_grad():
                    for x_pad, mask, tab, y_o, y_f, y_g in val_loader:
                        x_pad = x_pad.to(device, non_blocking=True)
                        mask = mask.to(device, non_blocking=True)
                        tab = tab.to(device, non_blocking=True)
                        y_o = y_o.to(device, non_blocking=True)
                        y_f = y_f.to(device, non_blocking=True)
                        y_g = y_g.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            lo, lf, lg = model(x_pad, mask, tab)
                        c_o += (lo.argmax(-1) == y_o).sum().item()
                        c_f += (lf.argmax(-1) == y_f).sum().item()
                        c_g += (lg.argmax(-1) == y_g).sum().item()
                        total += y_g.size(0)
                acc_o, acc_f, acc_g = c_o / total, c_f / total, c_g / total
                val_str = f" | Val O/F/G: {acc_o:.4f}/{acc_f:.4f}/{acc_g:.4f}"
                if acc_g > best_val_acc:
                    best_val_acc = acc_g
                    torch.save(
                        {
                            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                            "orders": orders,
                            "families": families,
                            "genera": genera,
                            "scaler_mean": scaler.mean_,
                            "scaler_scale": scaler.scale_,
                            "best_val_acc": best_val_acc,
                            "epoch": epoch,
                        },
                        args.ckpt,
                    )

            w_vals = famo.weights()
            elapsed = (time.time() - t0) / 60.0
            print(
                f"Epoch {epoch:02d}/{args.epochs} | SumCE: {tr_loss:.4f}{val_str} | "
                f"FAMO W(O/F/G): {w_vals[0]:.2f}/{w_vals[1]:.2f}/{w_vals[2]:.2f} | {elapsed:.1f}m"
            )

        print(f"[INFO] Loading best checkpoint ({args.ckpt}, Val Genus Acc: {best_val_acc:.4f})")
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    print(f"[INFO] Running 3-head PR2 inference (cos_power={args.cos_power}) on query.fasta...")
    prefix_to_orders, order_children, order_to_fams, fam_to_genera = build_3head_tree(
        ref_tax, orders, families, genera
    )

    qry_ds = H5SequenceDataset(args.h5, qry_ids, T_qry_s, labels=None)
    qry_loader = DataLoader(
        qry_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_infer,
        pin_memory=True,
    )

    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_pred)), exist_ok=True)
    with open(args.out_pred, "w") as out_f:
        out_f.write("id\tlineage\tconf\n")
        with torch.no_grad():
            for sids, x_pad, mask, tab in tqdm(qry_loader, desc="Predicting"):
                x_pad = x_pad.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lo, lf, lg, cos_g = model(x_pad, mask, tab, return_cosine=True)
                po = F.softmax(lo.float(), dim=-1).cpu().numpy()
                pf = F.softmax(lf.float(), dim=-1).cpu().numpy()
                pg = F.softmax(lg.float(), dim=-1).cpu().numpy()
                cg = cos_g.float().cpu().numpy()
                decoded = decode_batch_3head(
                    po,
                    pf,
                    pg,
                    cg,
                    prefix_to_orders,
                    order_children,
                    order_to_fams,
                    fam_to_genera,
                    cos_power=args.cos_power,
                )
                for sid, (lin_str, conf_str) in zip(sids, decoded):
                    out_f.write(f"{sid}\t{lin_str}\t{conf_str}\n")

    print(f"[DONE] Saved predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
