"""3-head hierarchical PR2 tree decoder and 1-NN cosine similarity gate."""
from collections import defaultdict

import torch
import torch.nn.functional as F


def build_3head_tree(ref_tax_dict: dict, orders, families, genera):
    """
    Build PR2 tree lookup structures so:
      - Ranks 0..5 (Domain..Order) are decoded from head_order
      - Rank 6 (Family) is decoded from head_family within the chosen Order
      - Rank 7 (Genus) is decoded from head_genus within the chosen Family
    """
    o2i = {k: i for i, k in enumerate(orders)}
    f2i = {k: i for i, k in enumerate(families)}
    g2i = {k: i for i, k in enumerate(genera)}

    prefix_to_orders = [defaultdict(set) for _ in range(6)]
    order_children = [defaultdict(set) for _ in range(5)]
    order_to_fams = defaultdict(set)
    fam_to_genera = defaultdict(set)

    for ranks in ref_tax_dict.values():
        lin = tuple(ranks)
        o_idx = o2i[lin[5]]
        f_idx = f2i[lin[6]]
        g_idx = g2i[lin[7]]
        for r in range(6):
            pref = lin[: r + 1]
            prefix_to_orders[r][pref].add(o_idx)
            if r < 5:
                order_children[r][pref].add(lin[: r + 2])
        order_to_fams[lin[:6]].add((lin[:7], f_idx))
        fam_to_genera[lin[:7]].add((lin[:8], g_idx))

    prefix_to_orders = [
        {k: sorted(v) for k, v in d.items()} for d in prefix_to_orders
    ]
    order_to_fams = {k: sorted(v) for k, v in order_to_fams.items()}
    fam_to_genera = {k: sorted(v) for k, v in fam_to_genera.items()}
    return prefix_to_orders, order_children, order_to_fams, fam_to_genera


def _decode_domain_to_family(po, pf, prefix_to_orders, order_children, order_to_fams):
    """Decode Domain..Family (ranks 0..6) with monotonic confidences."""
    root_domains = list(prefix_to_orders[0].keys())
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

    best_fam_pref = None
    best_fam_c = -1.0
    for fam_pref, f_idx in order_to_fams[cur_pref]:
        c = float(pf[f_idx])
        if c > best_fam_c:
            best_fam_c = c
            best_fam_pref = fam_pref
    confs.append(min(confs[-1], best_fam_c))
    return best_fam_pref, confs


def decode_batch_3head(
    po_np,
    pf_np,
    pg_np,
    cos_g_np,
    prefix_to_orders,
    order_children,
    order_to_fams,
    fam_to_genera,
    cos_power: float = 1.0,
):
    """
    Full 3-head hierarchical decoding with 100% PR2 consistency,
    monotonic confidences, and classifier-prototype cosine-gated genus confidence.
    """
    B = po_np.shape[0]
    results = []

    for i in range(B):
        best_fam_pref, confs = _decode_domain_to_family(
            po_np[i], pf_np[i], prefix_to_orders, order_children, order_to_fams
        )
        pg = pg_np[i]
        cg = cos_g_np[i]

        best_gen_pref = None
        best_gen_c = -1.0
        for gen_pref, g_idx in fam_to_genera[best_fam_pref]:
            raw_cos = max(0.0, float(cg[g_idx]))
            gate = (raw_cos ** cos_power) if cos_power > 0 else 1.0
            c = float(pg[g_idx]) * gate
            if c > best_gen_c:
                best_gen_c = c
                best_gen_pref = gen_pref
        confs.append(min(confs[-1], best_gen_c))

        results.append((";".join(best_gen_pref), ";".join(f"{c:.3f}" for c in confs)))
    return results


def decode_batch_3head_knn(
    po_np,
    pf_np,
    pg_np,
    knn_sim_np,
    prefix_to_orders,
    order_children,
    order_to_fams,
    fam_to_genera,
    knn_power: float = 2.0,
    pure_knn: bool = False,
):
    """
    3-head PR2 tree decoding with non-parametric 1-NN reference cosine gate at Genus:
    p_tilde = p_bar * s_q^p (or raw s_q when pure_knn=True).
    """
    B = po_np.shape[0]
    results = []

    for i in range(B):
        best_fam_pref, confs = _decode_domain_to_family(
            po_np[i], pf_np[i], prefix_to_orders, order_children, order_to_fams
        )
        pg = pg_np[i]
        ksim = max(0.0, min(1.0, float(knn_sim_np[i])))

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


def compute_1nn_cosine_similarity(z_query: torch.Tensor, ref_z_T: torch.Tensor) -> torch.Tensor:
    """Compute exact 1-NN cosine similarity between L2-normalized queries and transposed ref bank."""
    z_q = F.normalize(z_query.float(), p=2, dim=-1)
    return (z_q @ ref_z_T).max(dim=-1).values
