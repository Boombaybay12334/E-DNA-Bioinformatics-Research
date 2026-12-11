#!/usr/bin/env python3
"""
Fast, tree-consistent 2-model TSV prediction blender.
"""
import argparse


def load_preds(path):
    out = {}
    order = []
    with open(path) as f:
        header = f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            sid, lin, conf = line.split("\t")
            out[sid] = (lin.split(";"), [float(x) for x in conf.split(";")])
            order.append(sid)
    return order, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-a", required=True, help="First prediction TSV (e.g. RiNALMo)")
    ap.add_argument("--pred-b", required=True, help="Second prediction TSV (e.g. modelA)")
    ap.add_argument("--weight-a", type=float, default=0.5, help="Weight for pred-a (0..1)")
    ap.add_argument("--out-pred", required=True)
    args = ap.parse_args()

    wa = args.weight_a
    wb = 1.0 - wa
    order, pa = load_preds(args.pred_a)
    _, pb = load_preds(args.pred_b)

    with open(args.out_pred, "w") as out_f:
        out_f.write("id\tlineage\tconf\n")
        for sid in order:
            la, ca = pa[sid]
            lb, cb = pb[sid]
            n = min(len(la), len(lb))

            chosen_lin = []
            chosen_conf = []
            diverged_to = None  # None, 'a', or 'b'

            for r in range(n):
                if diverged_to is None and la[r] == lb[r]:
                    chosen_lin.append(la[r])
                    c = wa * ca[r] + wb * cb[r]
                elif diverged_to == "a":
                    chosen_lin.append(la[r])
                    c = wa * ca[r]
                elif diverged_to == "b":
                    chosen_lin.append(lb[r])
                    c = wb * cb[r]
                else:
                    sa = wa * ca[r]
                    sb = wb * cb[r]
                    if sa >= sb:
                        diverged_to = "a"
                        chosen_lin.append(la[r])
                        c = sa
                    else:
                        diverged_to = "b"
                        chosen_lin.append(lb[r])
                        c = sb

                if chosen_conf:
                    c = min(chosen_conf[-1], c)
                chosen_conf.append(c)

            out_f.write(
                f"{sid}\t{';'.join(chosen_lin)}\t{';'.join(f'{x:.3f}' for x in chosen_conf)}\n"
            )

    print(f"[DONE] Blended ({wa:.2f}/{wb:.2f}) -> {args.out_pred}")


if __name__ == "__main__":
    main()
