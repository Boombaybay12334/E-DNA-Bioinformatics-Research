"""8-feature sequence composition & dinucleotide entropy extractor."""
import math
from collections import Counter

TAB_COLS = [
    "seq_len",
    "gc_global",
    "gc_skew",
    "at_skew",
    "gc_5prime",
    "gc_mid",
    "gc_3prime",
    "dinuc_entropy",
]

TABULAR_COLS = ["id"] + TAB_COLS


def gc_fraction(seq: str) -> float:
    """Compute GC fraction of a nucleotide string."""
    if not seq:
        return 0.0
    g = seq.count("G")
    c = seq.count("C")
    return (g + c) / len(seq)


def compute_tabular_features(seq_id: str, seq: str) -> dict:
    """Compute the 8 sequence composition features for a single 18S V4 sequence."""
    s = seq.upper().replace("U", "T")
    L = len(s)
    eps = 1e-8

    a = s.count("A")
    t = s.count("T")
    g = s.count("G")
    c = s.count("C")

    gc_global = (g + c) / max(L, 1)
    gc_skew = (g - c) / (g + c + eps)
    at_skew = (a - t) / (a + t + eps)

    # Proportional thirds (immune to indels / minor primer clipping)
    t1 = L // 3
    t2 = (2 * L) // 3
    gc_5prime = gc_fraction(s[:t1])
    gc_mid = gc_fraction(s[t1:t2])
    gc_3prime = gc_fraction(s[t2:])

    # Dinucleotide Shannon entropy over valid ACGT dinucleotides
    dinucs = [s[i : i + 2] for i in range(L - 1) if s[i] in "ACGT" and s[i + 1] in "ACGT"]
    if dinucs:
        counts = Counter(dinucs)
        total = len(dinucs)
        dinuc_entropy = -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())
    else:
        dinuc_entropy = 0.0

    return {
        "id": seq_id,
        "seq_len": L,
        "gc_global": round(gc_global, 6),
        "gc_skew": round(gc_skew, 6),
        "at_skew": round(at_skew, 6),
        "gc_5prime": round(gc_5prime, 6),
        "gc_mid": round(gc_mid, 6),
        "gc_3prime": round(gc_3prime, 6),
        "dinuc_entropy": round(dinuc_entropy, 6),
    }
