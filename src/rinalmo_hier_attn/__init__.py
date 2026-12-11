"""RiNALMo-HierAttn: Open-Set Hierarchical 18S rRNA Taxonomic Classifier & Dark-Taxa Detector."""

from .dataset import H5SequenceDataset, collate_infer, collate_train
from .decoder import (
    build_3head_tree,
    compute_1nn_cosine_similarity,
    decode_batch_3head,
    decode_batch_3head_knn,
)
from .features import TAB_COLS, TABULAR_COLS, compute_tabular_features, gc_fraction
from .io import (
    GENUS_IDX,
    RANKS,
    clean_name,
    depth_of,
    kmer_ids,
    load_ref_taxonomy,
    load_tabular,
    read_fasta,
    read_lineages,
    set_seed,
    write_fasta,
)
from .model import FAMO, CosineClassifier, MaskedLightAttention, RiNALMoHierAttn

__all__ = [
    "RANKS",
    "GENUS_IDX",
    "TAB_COLS",
    "TABULAR_COLS",
    "clean_name",
    "read_fasta",
    "write_fasta",
    "read_lineages",
    "depth_of",
    "kmer_ids",
    "load_ref_taxonomy",
    "load_tabular",
    "set_seed",
    "gc_fraction",
    "compute_tabular_features",
    "MaskedLightAttention",
    "CosineClassifier",
    "RiNALMoHierAttn",
    "FAMO",
    "H5SequenceDataset",
    "collate_train",
    "collate_infer",
    "build_3head_tree",
    "decode_batch_3head",
    "decode_batch_3head_knn",
    "compute_1nn_cosine_similarity",
]
