#!/usr/bin/env python3
"""
Download pretrained RiNALMo-HierAttn-Ens3 production artifacts (prod_full_pr2):
  - 3-seed checkpoints: ckpt_rinalmo_prod_s42.pt, s43.pt, s44.pt
  - 3 cached 512-d reference banks (46,509 PR2 seqs): ref_z_genus_prod_s42.pt, s43.pt, s44.pt
  - Filtered PR2 taxonomy table: ref.tax.tsv

Supports downloading from a Hugging Face Hub repository (--repo-id) or a Zenodo record.
"""
import argparse
import os
from pathlib import Path

ARTIFACT_FILES = [
    "ckpt_rinalmo_prod_s42.pt",
    "ckpt_rinalmo_prod_s43.pt",
    "ckpt_rinalmo_prod_s44.pt",
    "ref_z_genus_prod_s42.pt",
    "ref_z_genus_prod_s43.pt",
    "ref_z_genus_prod_s44.pt",
    "ref.tax.tsv",
]


def download_from_hf(repo_id: str, out_dir: Path, revision: str = "main") -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub: pip install huggingface_hub") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ARTIFACT_FILES:
        print(f"[INFO] Downloading {fname} from hf://{repo_id}@{revision} ...")
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            revision=revision,
            local_dir=str(out_dir),
        )
    print(f"[DONE] All {len(ARTIFACT_FILES)} artifacts saved to {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Download RiNALMo-HierAttn-Ens3 prod_full_pr2 artifacts.")
    ap.add_argument(
        "--repo-id",
        default=os.environ.get("EDNA_HF_REPO", "Abhinav12334/rinalmo-hier-attn-pr2"),
        help="Hugging Face Hub repository ID hosting prod_full_pr2 artifacts",
    )
    ap.add_argument("--revision", default="main", help="HF Hub branch/tag/commit")
    ap.add_argument(
        "--out-dir",
        default="models/prod_full_pr2",
        help="Target directory for checkpoints, ref banks, and ref.tax.tsv",
    )
    args = ap.parse_args()

    download_from_hf(args.repo_id, Path(args.out_dir), revision=args.revision)


if __name__ == "__main__":
    main()
