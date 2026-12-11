"""Shared FASTA, taxonomy, and reproducibility I/O helpers."""
import csv
import random
import re

import numpy as np
import torch

# PR2-style ranks. Holdout/evaluation works on any contiguous prefix of these.
RANKS = [
    "domain",
    "supergroup",
    "division",
    "subdivision",
    "class",
    "order",
    "family",
    "genus",
    "species",
]
GENUS_IDX = RANKS.index("genus")  # 7 -> depth 8 means "assigned to genus"

_clean = re.compile(r"[,;:=\s]")
_LUT = {"A": 0, "C": 1, "G": 2, "T": 3}


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_name(name: str) -> str:
    """Return a SINTAX/IDTAXA-safe taxon name."""
    return _clean.sub("_", name.strip())


def read_fasta(path: str):
    """Read a FASTA file into (ids, sequences) with U->T normalization."""
    ids, seqs = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line[0] == ">":
                ids.append(line[1:].split()[0].split(";")[0])
                seqs.append([])
            else:
                seqs[-1].append(line.upper().replace("U", "T"))
    return ids, ["".join(s) for s in seqs]


def write_fasta(path: str, ids, seqs, headers=None) -> None:
    """Write sequences to a FASTA file."""
    with open(path, "w") as f:
        for i, (sid, s) in enumerate(zip(ids, seqs)):
            h = headers[i] if headers else sid
            f.write(f">{h}\n{s}\n")


def read_lineages(path: str) -> dict:
    """Read TSV (`id <TAB> rank1;rank2;...`) into `{id: tuple of len(RANKS)}` padded with ''."""
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or parts[0] == "id":
                continue
            names = [clean_name(x) if x else "" for x in parts[1].split(";")]
            out[parts[0]] = tuple((names + [""] * len(RANKS))[: len(RANKS)])
    return out


def depth_of(path) -> int:
    """Return the number of non-empty prefix ranks in a taxonomy tuple."""
    d = 0
    for n in path:
        if n == "":
            break
        d += 1
    return d


def kmer_ids(seq: str, k: int) -> np.ndarray:
    """Unique k-mer integer codes; windows containing non-ACGT are skipped."""
    ids, code, valid, mask = set(), 0, 0, (1 << (2 * k)) - 1
    for ch in seq:
        v = _LUT.get(ch)
        if v is None:
            code, valid = 0, 0
            continue
        code = ((code << 2) | v) & mask
        valid += 1
        if valid >= k:
            ids.add(code)
    return np.fromiter(ids, dtype=np.int64, count=len(ids))


def load_ref_taxonomy(path: str) -> dict:
    """Load `ref.tax.tsv` (`<id>\\t<9-rank semicolon lineage>`) returning 8 ranks (Domain..Genus)."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sid, lineage = line.split("\t", 1)
            out[sid] = lineage.split(";")[:8]
    return out


def load_tabular(path: str, cols=None) -> dict:
    """Load precomputed 8-feature tabular TSV into `{id: [float, ...]}`."""
    if cols is None:
        from .features import TAB_COLS

        cols = TAB_COLS
    out = {}
    with open(path) as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            out[row["id"]] = [float(row[c]) for c in cols]
    return out
