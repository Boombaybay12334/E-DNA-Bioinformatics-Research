#!/usr/bin/env python3
"""
Extract raw per-nucleotide RiNALMo-giga embeddings (FP16 HDF5) and
8 external tabular features (TSV) for 18S V4 sequences.
"""
import argparse
import csv
import os
import sys

import h5py
import numpy as np
import torch
from multimolecule import RiNALMoModel, RnaTokenizer
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rinalmo_hier_attn.features import TABULAR_COLS, compute_tabular_features
from rinalmo_hier_attn.io import read_fasta


def main():
    ap = argparse.ArgumentParser(description="Extract RiNALMo-giga FP16 embeddings and 8 tabular features.")
    ap.add_argument("--fasta", required=True, help="Input V4 FASTA (e.g., pr2_v4.fasta or sample_v4.fasta)")
    ap.add_argument("--out-dir", required=True, help="Output directory for .h5 and .tsv")
    ap.add_argument("--model", default="multimolecule/rinalmo-giga", help="HuggingFace RiNALMo model ID")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size (8 is safe for 8GB VRAM)")
    ap.add_argument("--limit", type=int, default=0, help="If >0, only process first N sequences (smoke test)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Model: {args.model}")

    ids, seqs = read_fasta(args.fasta)
    if args.limit > 0:
        ids, seqs = ids[: args.limit], seqs[: args.limit]
    print(f"[INFO] Loaded {len(ids)} sequences from {args.fasta}")

    # 1. Write 8 external tabular features
    tsv_path = os.path.join(args.out_dir, "v4_tabular_features.tsv")
    with open(tsv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TABULAR_COLS, delimiter="\t")
        writer.writeheader()
        for sid, seq in zip(ids, seqs):
            writer.writerow(compute_tabular_features(sid, seq))
    print(f"[INFO] Wrote tabular features -> {tsv_path}")

    # 2. Load RiNALMo model & tokenizer
    tokenizer = RnaTokenizer.from_pretrained(args.model)
    model = RiNALMoModel.from_pretrained(args.model, torch_dtype=torch.float16).to(device)
    model.eval()

    model_short = args.model.split("/")[-1].replace("-", "_")
    h5_path = os.path.join(args.out_dir, f"{model_short}_raw.h5")

    # 3. Open HDF5 in append mode (supports resuming)
    with h5py.File(h5_path, "a") as hf:
        existing = set(hf.keys())
        todo = [(sid, seq) for sid, seq in zip(ids, seqs) if sid not in existing]
        if existing:
            print(f"[INFO] Resuming: {len(existing)} already done, {len(todo)} remaining.")

        # Sort by length to minimize padding overhead
        todo.sort(key=lambda x: len(x[1]))

        # Identify special token IDs to strip ([CLS], [EOS], [PAD])
        special_ids = set(tokenizer.all_special_ids)

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            for i in tqdm(range(0, len(todo), args.batch_size), desc="Extracting RiNALMo"):
                batch = todo[i : i + args.batch_size]
                b_ids = [x[0] for x in batch]
                b_seqs = [x[1].upper().replace("T", "U") for x in batch]

                enc = tokenizer(
                    b_seqs,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1022,
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)

                out = model(input_ids=input_ids, attention_mask=attention_mask)
                hidden = out.last_hidden_state  # (B, T, D)

                # Move batch to CPU once, then strip special/pad tokens per sequence
                hidden_np = hidden.detach().cpu().numpy().astype(np.float16)
                ids_np = enc["input_ids"].numpy()

                for j, sid in enumerate(b_ids):
                    valid_mask = np.isin(ids_np[j], list(special_ids), invert=True)
                    seq_emb = hidden_np[j][valid_mask]  # (L, D)
                    hf.create_dataset(sid, data=seq_emb, dtype="float16")

    print(f"[INFO] Done! Raw FP16 embeddings saved -> {h5_path}")


if __name__ == "__main__":
    main()
