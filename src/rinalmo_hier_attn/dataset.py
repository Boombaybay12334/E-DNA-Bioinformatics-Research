"""HDF5 sequence embedding dataset and variable-length batch collators."""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class H5SequenceDataset(Dataset):
    """Streams raw (L, 1280) FP16 token matrices directly from HDF5."""

    def __init__(self, h5_path: str, ids, tab_matrix: np.ndarray, labels=None):
        self.h5_path = h5_path
        self.ids = ids
        self.tab_matrix = tab_matrix.astype(np.float32)
        self.labels = labels
        self.hf = None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        if self.hf is None:
            self.hf = h5py.File(self.h5_path, "r")
        sid = self.ids[idx]
        seq_emb = self.hf[sid][:]  # (L, 1280) fp16
        tab = self.tab_matrix[idx]
        if self.labels is None:
            return sid, seq_emb, tab
        return (
            seq_emb,
            tab,
            self.labels[0][idx],
            self.labels[1][idx],
            self.labels[2][idx],
        )


def collate_train(batch):
    """Pad variable-length sequence embeddings and stack labels for training."""
    seqs, tabs, y_o, y_f, y_g = zip(*batch)
    max_len = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    bsz = len(seqs)

    x_pad = torch.zeros((bsz, max_len, dim), dtype=torch.float16)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    for i, s in enumerate(seqs):
        L = s.shape[0]
        x_pad[i, :L] = torch.from_numpy(s)
        mask[i, :L] = True

    tab_t = torch.from_numpy(np.stack(tabs, axis=0))
    return (
        x_pad,
        mask,
        tab_t,
        torch.tensor(y_o, dtype=torch.long),
        torch.tensor(y_f, dtype=torch.long),
        torch.tensor(y_g, dtype=torch.long),
    )


def collate_infer(batch):
    """Pad variable-length sequence embeddings for inference."""
    sids, seqs, tabs = zip(*batch)
    max_len = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    bsz = len(seqs)

    x_pad = torch.zeros((bsz, max_len, dim), dtype=torch.float16)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    for i, s in enumerate(seqs):
        L = s.shape[0]
        x_pad[i, :L] = torch.from_numpy(s)
        mask[i, :L] = True

    tab_t = torch.from_numpy(np.stack(tabs, axis=0))
    return list(sids), x_pad, mask, tab_t
