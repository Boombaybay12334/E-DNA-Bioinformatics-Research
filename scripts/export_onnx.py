#!/usr/bin/env python3
"""
Export a trained RiNALMo-HierAttn checkpoint (.pt) to ONNX with dynamic
batch_size and seq_len axes, and numerically verify outputs against PyTorch.

Note: ONNX exports the lightweight 4-layer downstream head (20.2M params)
decoupled from the frozen 650M RiNALMo-giga backbone.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rinalmo_hier_attn import TAB_COLS, RiNALMoHierAttn


class RiNALMoHierAttnONNXWrapper(nn.Module):
    """ONNX-friendly wrapper returning (logits_order, logits_family, logits_genus, cos_genus, z_genus)."""

    def __init__(self, model: RiNALMoHierAttn):
        super().__init__()
        self.model = model

    def forward(self, x_bld: torch.Tensor, mask: torch.Tensor, tab: torch.Tensor):
        return self.model(x_bld, mask, tab, return_cosine=True, return_z_genus=True)


def main():
    ap = argparse.ArgumentParser(description="Export RiNALMo-HierAttn checkpoint to ONNX.")
    ap.add_argument("--ckpt", required=True, help="Path to trained .pt checkpoint")
    ap.add_argument("--out-onnx", required=True, help="Output .onnx file path")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    ap.add_argument("--seq-len", type=int, default=380, help="Dummy sequence length for export/verification")
    ap.add_argument("--batch-size", type=int, default=2, help="Dummy batch size for export/verification")
    ap.add_argument("--skip-verify", action="store_true", help="Skip onnxruntime numerical verification")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    orders = ckpt["orders"]
    families = ckpt["families"]
    genera = ckpt["genera"]

    model = RiNALMoHierAttn(
        in_dim=1280,
        tab_dim=len(TAB_COLS),
        n_order=len(orders),
        n_family=len(families),
        n_genus=len(genera),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    wrapper = RiNALMoHierAttnONNXWrapper(model).eval()

    x_dummy = torch.randn(args.batch_size, args.seq_len, 1280, dtype=torch.float32)
    mask_dummy = torch.ones(args.batch_size, args.seq_len, dtype=torch.bool)
    tab_dummy = torch.randn(args.batch_size, len(TAB_COLS), dtype=torch.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_onnx)), exist_ok=True)
    input_names = ["x_bld", "mask", "tab"]
    output_names = ["logits_order", "logits_family", "logits_genus", "cos_genus", "z_genus"]
    dynamic_axes = {
        "x_bld": {0: "batch_size", 1: "seq_len"},
        "mask": {0: "batch_size", 1: "seq_len"},
        "tab": {0: "batch_size"},
        "logits_order": {0: "batch_size"},
        "logits_family": {0: "batch_size"},
        "logits_genus": {0: "batch_size"},
        "cos_genus": {0: "batch_size"},
        "z_genus": {0: "batch_size"},
    }

    print(f"[INFO] Exporting {args.ckpt} -> {args.out_onnx} (opset={args.opset})")
    torch.onnx.export(
        wrapper,
        (x_dummy, mask_dummy, tab_dummy),
        args.out_onnx,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"[DONE] Exported ONNX model -> {args.out_onnx}")

    if args.skip_verify:
        return

    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        print(f"[WARN] Skipping verification (missing dependency: {exc})")
        return

    onnx_model = onnx.load(args.out_onnx)
    onnx.checker.check_model(onnx_model)
    print("[OK] onnx.checker.check_model passed.")

    sess = ort.InferenceSession(args.out_onnx, providers=["CPUExecutionProvider"])
    # Test with a different batch size and sequence length to verify dynamic axes
    x_test = torch.randn(args.batch_size + 1, args.seq_len + 25, 1280, dtype=torch.float32)
    mask_test = torch.ones(args.batch_size + 1, args.seq_len + 25, dtype=torch.bool)
    mask_test[-1, -10:] = False
    tab_test = torch.randn(args.batch_size + 1, len(TAB_COLS), dtype=torch.float32)

    with torch.no_grad():
        pt_outs = [o.numpy() for o in wrapper(x_test, mask_test, tab_test)]

    ort_outs = sess.run(
        output_names,
        {
            "x_bld": x_test.numpy(),
            "mask": mask_test.numpy(),
            "tab": tab_test.numpy(),
        },
    )

    for name, pt_arr, ort_arr in zip(output_names, pt_outs, ort_outs):
        max_diff = float(np.max(np.abs(pt_arr - ort_arr)))
        print(f"[VERIFY] {name}: max_abs_diff = {max_diff:.2e}")
        assert max_diff < 1e-4, f"Numerical mismatch for {name}: {max_diff}"

    print("[DONE] ONNX numerical verification passed across all outputs.")


if __name__ == "__main__":
    main()
