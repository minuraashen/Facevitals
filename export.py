#!/usr/bin/env python3
"""Export the structurally reparameterised model: deployment checkpoint, TorchScript, ONNX (+ONNX Runtime), FP16 check.

Every export is validated against the PyTorch fused model on identical inputs; failures are reported, not hidden.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from models.rep_spatial import reparameterize
from utils.checkpoints import atomic_save
from utils.pipeline import load_model


def errors(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    d = (a - b).abs()
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), max_rel=float(d.max() / max(a.abs().max(), 1e-12)))


def real_batch(exp: Path, n: int = 4):
    import yaml
    from utils.pipeline import make_windows, split_table
    cfg = yaml.safe_load(open(exp / "training_config.yaml"))
    table, cdir = split_table(cfg)
    ds, _ = make_windows(cfg, table, cdir, "val", 4.0)
    items = [ds[i] for i in range(0, min(len(ds), n * 7), 7)][:n]
    return {k: torch.stack([it[k] for it in items]) for k in ("x", "skin", "qf", "dt")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    dev = torch.device("cpu")
    model, cfg, st = load_model(exp / a.ckpt, dev)
    fused = reparameterize(model)
    rep = {}
    atomic_save(dict(model=model.state_dict(), model_config=cfg.to_dict()), exp / "repphys_unfused.pt")
    atomic_save(dict(model=fused.state_dict(), model_config=cfg.to_dict(), deployed=True), exp / "repphys_fused.pt")
    rep["checkpoint_mb"] = {"unfused": (exp / "repphys_unfused.pt").stat().st_size / 1e6, "fused": (exp / "repphys_fused.pt").stat().st_size / 1e6}
    try:
        b = real_batch(exp)
        ins = (b["x"], b["skin"], b["qf"], b["dt"])
    except Exception as e:
        rep["real_batch_error"] = repr(e)
        T = a.T
        ins = (torch.rand(2, T, 3, 36, 36) * 0.5 + 0.2, torch.ones(2, T, 1, 36, 36), torch.full((2, T, 6), 0.8), torch.full((2, T), 0.05))
    T = ins[0].shape[1]
    with torch.no_grad():
        y_u, y_f = model(*ins)["bvp"], fused(*ins)["bvp"]
    rep["fusion_equivalence_real_windows"] = errors(y_u, y_f)
    # ---- TorchScript (trace of the fused sequence model)
    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, x, skin, qf, dt):
            o = self.m(x, skin, qf, dt)
            return o["bvp"], o["q"]
    w = Wrap(fused).eval()
    try:
        ts = torch.jit.trace(w, ins, check_trace=False)
        ts.save(str(exp / "repphys_fused.torchscript.pt"))
        with torch.no_grad():
            rep["torchscript"] = dict(status="ok", **errors(y_f, torch.jit.load(str(exp / "repphys_fused.torchscript.pt"))(*ins)[0]))
    except Exception as e:
        rep["torchscript"] = dict(status="failed", error=repr(e)[:400])
    # ---- ONNX + ONNX Runtime
    try:
        path = exp / "repphys_fused.onnx"
        torch.onnx.export(w, ins, str(path), opset_version=a.opset, input_names=["x", "skin", "qf", "dt"],
                          output_names=["bvp", "q"], dynamic_axes={k: {0: "batch"} for k in ("x", "skin", "qf", "dt", "bvp", "q")},
                          dynamo=False)
        import onnx
        import onnxruntime as ort
        g = onnx.load(str(path))
        ops = sorted({n.op_type for n in g.graph.node})
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        o = sess.run(None, {k: v.numpy() for k, v in zip(("x", "skin", "qf", "dt"), ins)})
        rep["onnx"] = dict(status="ok", opset=a.opset, size_mb=path.stat().st_size / 1e6, operators=ops, n_nodes=len(g.graph.node),
                           runtime="onnxruntime-cpu " + ort.__version__, **errors(y_f, torch.from_numpy(o[0])))
    except Exception as e:
        rep["onnx"] = dict(status="failed", error=repr(e)[:600])
    # ---- FP16 (GPU autocast) accuracy check; INT8 / LiteRT are not attempted
    if torch.cuda.is_available():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            y16 = fused.cuda()(*[t.cuda() for t in ins])["bvp"]
        rep["fp16_autocast_gpu"] = errors(y_f, y16)
        fused.cpu()
    rep["not_attempted"] = ["INT8 quantisation (only after validated FP model; not done in Round 1)", "LiteRT/TFLite conversion (no converter installed)"]
    rep["non_foldable"] = ("noise-aware temporal normaliser, quality gate, quality-weighted pooling and the SSM scan are nonlinear / input-dependent "
                           "and are NOT fused; only the Rep spatial and temporal linear branches are folded.")
    json.dump(rep, open(exp / "export_report.json", "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
