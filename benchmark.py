#!/usr/bin/env python3
"""Efficiency benchmark: parameters, MACs/FLOPs, memory, latency (CPU/GPU, batch 1), fused vs unfused, per-stage pipeline.

Neural-network-only timings are reported separately from end-to-end application timings. MACs count Conv/Linear/
Norm layers via hooks; the custom state-space and normalisation recurrences are registered with an explicit analytic
estimate and flagged as such. Transcendental ops (exp/sin/cos in the SSM scan) are not MACs and are listed separately.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from models.normalization import NoiseAwareTN
from models.physiological_ssm import QGSSM
from models.rep_spatial import reparameterize
from models.repphys_ssm import RepPhysConfig, RepPhysSSM, power_spectrum
from utils.profiling import (StageTimer, checkpoint_size_mb, count_macs, count_params, latency, peak_gpu_memory_mb,
                             register_custom_macs, state_memory_bytes, throughput_fps)


def _ssm_macs(m: QGSSM, inputs, out) -> int:
    u = inputs[0]
    B, T, C, H, W = u.shape
    G = (m.grid if (m.grid and m.grid < H) else H) ** 2
    lin = C * C + C * m.N + 2 * C * m.N                     # dt_proj, b_proj, c_proj
    scan = C * m.N * 16                                     # complex recurrence, ZOH input term, readout (real mul-adds)
    return int(B * T * G * (lin + scan))


def _tn_macs(m: NoiseAwareTN, inputs, out) -> int:
    return int(inputs[0].numel() * 14)                      # clipped mean/variance recursion + normalisation (elementwise)


register_custom_macs(QGSSM, _ssm_macs)
register_custom_macs(NoiseAwareTN, _tn_macs)


def build(cfg_path: str | None, ckpt: str | None, device):
    if ckpt:
        from utils.pipeline import load_model
        m, cfg, _ = load_model(ckpt, device)
        return m, cfg
    cfg = RepPhysConfig()
    return RepPhysSSM(cfg).to(device).eval(), cfg


def example(cfg: RepPhysConfig, device, T: int = 200, B: int = 1):
    x = torch.rand(B, T, 3, cfg.input_size, cfg.input_size, device=device) * 0.5 + 0.2
    return (x, torch.ones(B, T, 1, cfg.input_size, cfg.input_size, device=device),
            torch.full((B, T, cfg.n_quality), 0.8, device=device), torch.full((B, T), 1.0 / cfg.fs, device=device))


def bench_variant(model, cfg, device_name: str, iters_seq: int, iters_step: int, T: int = 200) -> dict:
    dev = torch.device(device_name)
    model = model.to(dev).eval()
    x, skin, qf, dt = example(cfg, dev, T)
    res = {}
    with torch.no_grad():
        res["sequence_window"] = latency(lambda: model(x, skin, qf, dt), warmup=5, iters=iters_seq, device=device_name)
        st = {"s": None}

        def step():
            _, _, st["s"] = model.step(x[:, 0], skin[:, 0], qf[:, 0], dt[:, 0], st["s"])
        step()
        res["stream_per_frame"] = latency(step, warmup=20, iters=iters_step, device=device_name)
        res["stream_fps"] = throughput_fps(res["stream_per_frame"]["mean_ms"], 1)
        res["sequence_fps"] = throughput_fps(res["sequence_window"]["mean_ms"], T)
        if dev.type == "cuda":
            res["peak_gpu_mem_mb"] = peak_gpu_memory_mb(lambda: model(x, skin, qf, dt))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out", default=str(REPO / "results" / "benchmark"))
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--step-iters", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    model, cfg = build(None, a.ckpt, cpu)
    # non-trivial BN statistics when benchmarking an untrained model do not change cost
    fused = reparameterize(model)
    R = {"config": cfg.to_dict(), "checkpoint": a.ckpt}
    R["params"] = {"unfused": count_params(model), "deploy": count_params(fused)}
    ex = example(cfg, cpu, 200)
    for name, m in (("unfused", model), ("fused", fused)):
        mc = count_macs(m, ex)
        R.setdefault("macs", {})[name] = dict(total_macs_window=mc["macs"], macs_per_frame=mc["macs"] / 200, gflops_window=mc["flops"] / 1e9,
                                              unsupported=[f"{n}:{c}" for n, c in mc["unsupported"]])
    R["note_macs"] = ("MACs: Conv/Linear/Norm via hooks; SSM and normaliser recurrences use analytic estimates (QGSSM: projections + 16 "
                      "real mul-adds per state element; TN: 14 elementwise ops per pixel); exp/sin/cos/expm1 in the scan are not counted.")
    with torch.no_grad():
        st = model.init_stream(ex[0][:, 0])
    R["recurrent_state_bytes"] = state_memory_bytes(st)
    sd = {"model": model.state_dict()}
    R["checkpoint_size_mb"] = {"unfused": checkpoint_size_mb(model.state_dict()), "deploy": checkpoint_size_mb(fused.state_dict())}
    R["initial_observation_time_s"] = 10.0
    for threads in (1, torch.get_num_threads()):
        torch.set_num_threads(threads)
        R.setdefault("latency_cpu", {})[f"threads_{threads}"] = {
            "unfused": bench_variant(model, cfg, "cpu", a.iters, a.step_iters),
            "fused": bench_variant(fused, cfg, "cpu", a.iters, a.step_iters)}
    if torch.cuda.is_available():
        R["latency_gpu"] = {"unfused": bench_variant(model, cfg, "cuda", 50, a.step_iters),
                            "fused": bench_variant(fused, cfg, "cuda", 50, a.step_iters)}
        R["gpu"] = torch.cuda.get_device_name(0)
        model.to(cpu); fused.to(cpu)
    # ---- application stages (CPU, single thread)
    torch.set_num_threads(1)
    R["stages_ms"] = stage_timings(cfg, fused)
    json.dump(R, open(out / "benchmark.json", "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("params", "macs", "recurrent_state_bytes", "checkpoint_size_mb")}, indent=1, default=float))
    for dev in ("latency_cpu", "latency_gpu"):
        if dev in R:
            print(dev, json.dumps(R[dev], indent=1, default=lambda o: round(float(o), 3))[:2500])
    print("stages_ms", json.dumps(R["stages_ms"], indent=1))


def stage_timings(cfg, fused) -> dict:
    """Per-update latency of every pipeline stage (CPU, 1 thread): front end per frame, neural step, spectrum,
    classical DSP per window, fusion and tracking per update."""
    import cv2
    from dsp.bayesian_tracker import BayesianHarmonicTracker
    from dsp.classical import ClassicalBranch
    from dsp.spectral_fusion import fuse_spectra, normalized_spectrum, quality_score, spectral_features
    out = {}
    st = StageTimer("cpu")
    # front end (detection every 0.1 s, tracking in between, ROI sampling) on a real or synthetic 640x480 frame
    from facevitals.config import Config
    from facevitals.extract import _Branch
    vids = sorted((REPO / "Dataset" / "Hospital").glob("S_N*Resting*"))
    frames = []
    if vids:
        cap = cv2.VideoCapture(str(vids[0]))
        while len(frames) < 90:
            ok, f = cap.read()
            if not ok:
                break
            s = 640 / max(f.shape[:2])
            frames.append(cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA))
        cap.release()
    if frames:
        br = _Branch("bench", "base", Config(), 0)
        t0 = time.perf_counter()
        for i, f in enumerate(frames):
            br.push(i / 30.0, f)
        out["front_end_per_frame_ms(640px, landmarks 10Hz + ROI sampling)"] = (time.perf_counter() - t0) / len(frames) * 1e3
    x, skin, qf, dt = example(cfg, torch.device("cpu"), 1)
    with torch.no_grad():
        s = {"s": None}

        def step():
            _, _, s["s"] = fused.step(x[:, 0], skin[:, 0], qf[:, 0], dt[:, 0], s["s"])
        step()
        out["neural_step_per_frame_ms(fused)"] = latency(step, 20, 300)["mean_ms"]
    bpm = torch.arange(42.0, 181.0, 1.0)
    sig = torch.randn(1, 200)
    out["neural_spectrum_per_update_ms"] = latency(lambda: power_spectrum(sig, cfg.fs, bpm), 10, 200)["mean_ms"]
    rng = np.random.default_rng(0)
    n = 600
    cache = dict(t=np.arange(n) / 30.0, rgb=100 + rng.standard_normal((n, 8, 3)), cnt=np.full((n, 8), 500.0), motion=rng.standard_normal((n, 4)) * 0.1 + [300, 200, 80, 0])
    cb = ClassicalBranch()
    t0 = time.perf_counter(); r = cb.process(cache); dtc = time.perf_counter() - t0
    out["classical_dsp_per_window_update_ms(amortised)"] = dtc / max(len(r["t"]), 1) * 1e3
    Pn = np.abs(rng.standard_normal(len(r["grid"]))); Pn /= Pn.sum(); Pc = Pn[::-1].copy()
    out["fusion_per_update_ms"] = latency(lambda: (fuse_spectra(Pn, Pc, 0.6, 0.4, 4.0), quality_score(spectral_features(Pn, r["grid"]))), 10, 300)["mean_ms"]
    trk = BayesianHarmonicTracker(grid=r["grid"])
    out["tracker_per_update_ms"] = latency(lambda: trk.update(Pn, 0.7, 1.0), 10, 300)["mean_ms"]
    return out


if __name__ == "__main__":
    main()
