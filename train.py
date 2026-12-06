#!/usr/bin/env python3
"""Train RepPhys-SSM with weak (recording-level HR) supervision. Resumable, atomic checkpoints, patient-wise splits."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from datasets.augment import AugConfig, physical_augment
from datasets.dataset import HRWindowDataset, VideoStore
from datasets.metadata import audit_labels, build_split_table, check_leakage, load_manifest, write_subject_split
from datasets.preprocessing import cache_dir
from models.normalization import estimate_noise_coeffs
from models.repphys_ssm import RepPhysConfig, RepPhysSSM, power_spectrum
from utils.checkpoints import (CheckpointManager, append_history_csv, atomic_save, experiment_dir, make_state,
                               restore_rng_state, save_yaml)
from utils.metrics import hr_metrics
from utils.training import (aggregate_recordings, bpm_grid, hr_losses, predict_windows, shuffle_penalty, shuffle_time,
                            symmetric_kl)


def load_cfg(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(open(path))
    for o in overrides or []:
        k, v = o.split("=", 1)
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(v)
    return cfg


def seed_all(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_model_cfg(cfg: dict, noise: dict | None) -> RepPhysConfig:
    m = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg["model"].items()}
    mc = RepPhysConfig(fs=cfg["data"]["fs"], **m)
    if noise:
        mc.tn_a, mc.tn_b = noise["a"], noise["b"]
    return mc


def get_noise(cfg: dict, train_ids: list[str], cdir: Path) -> dict:
    p = cdir / "noise_coeffs.json"
    if p.exists():
        return json.load(open(p))
    crops = []
    for v in train_ids:
        f = cdir / f"{v}.npz"
        if f.exists():
            d = np.load(f)
            ok = d["cnt"][:, 0] > 0
            if ok.sum() > 40:
                crops.append(d["crops"][ok][:200])
    est = estimate_noise_coeffs(crops)
    est["n_videos"] = len(crops)
    json.dump(est, open(p, "w"), indent=1)
    return est


def lr_at(step: int, total: int, warm: int, base: float) -> float:
    if step < warm:
        return base * (step + 1) / warm
    return 0.5 * base * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "repphys_ssm.yaml"))
    ap.add_argument("--name", default="repphys")
    ap.add_argument("--exp-dir", help="reuse (resume) an existing experiment directory")
    ap.add_argument("--set", nargs="*", default=[], help="override config, e.g. train.epochs=5")
    ap.add_argument("--max-videos", type=int, default=0, help="debug: limit videos per split")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    seed_all(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = {k: (REPO / v) for k, v in cfg["paths"].items()}
    dcfg, tcfg, lcfg = cfg["data"], cfg["train"], cfg["loss"]

    # ------------------------------------------------ data
    manifest = load_manifest(P["manifest"])
    table = build_split_table(manifest, P["splits"], dcfg["val_fold"])
    check_leakage(table)
    from facevitals.config import FrontEndConfig
    from dataclasses import asdict
    cdir = cache_dir(P["cache_root"], asdict(FrontEndConfig()))
    avail = {p.stem for p in cdir.glob("*.npz")}
    table = table[table.video_id.isin(avail)].reset_index(drop=True)
    if a.max_videos:
        table = pd.concat([g.head(a.max_videos) for _, g in table.groupby("split")]).reset_index(drop=True)
    exp = Path(a.exp_dir) if a.exp_dir else experiment_dir(P["ckpt_root"], a.name)
    exp.mkdir(parents=True, exist_ok=True)
    write_subject_split(table, exp / "subject_split.csv")
    save_yaml(exp / "training_config.yaml", cfg)
    print(f"experiment {exp}\nrecordings: {table.split.value_counts().to_dict()}  labels: {audit_labels(table)}", flush=True)

    stores, sets = {}, {}
    for s in ("train", "val"):
        ids = table[table.split == s].video_id.tolist()
        stores[s] = VideoStore(cdir, ids, dcfg["fs"])
    sets["train"] = HRWindowDataset(stores["train"], table, dcfg["win_s"], dcfg["stride_s"], True, dcfg["windows_per_video"], cfg["seed"])
    sets["val"] = HRWindowDataset(stores["val"], table, dcfg["win_s"], dcfg["stride_s"], False)
    noise = get_noise(cfg, table[table.split == "train"].video_id.tolist(), cdir)
    print(f"noise model a={noise['a']:.3e} b={noise['b']:.3e} (R2={noise['r2']:.2f}, {noise['n_videos']} train videos)", flush=True)

    mcfg = make_model_cfg(cfg, noise)
    model = RepPhysSSM(mcfg).to(dev)
    print("params", model.param_counts(), flush=True)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(("omega", "gamma_raw", "a_raw", "b_raw", "kappa_raw")) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tcfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}], lr=tcfg["lr"])
    amp = tcfg["amp"] if dev.type == "cuda" else "off"
    adt = torch.bfloat16 if amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))

    bpm = bpm_grid(dcfg["bpm_lo"], dcfg["bpm_hi"], dcfg["bpm_step"], dev)
    bpm_np = bpm.cpu().numpy()
    signature = dict(model=mcfg.to_dict(), split=table[["video_id", "split"]].sort_values("video_id").values.tolist(), cache=cdir.name, win=dcfg["win_s"])
    ck = CheckpointManager(exp)
    start_epoch, best, bad = 0, float("inf"), 0
    state = None if a.no_resume else ck.load_latest(signature, map_location="cpu")
    if state is not None:
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        if state.get("scaler"): scaler.load_state_dict(state["scaler"])
        start_epoch, best = state["epoch"] + 1, state["best_metric"]
        bad = (state["early_stop_state"] or {}).get("bad", 0)
        restore_rng_state(state["rng"])
        print(f"resumed from epoch {state['epoch']} (best val MAE {best:.2f})", flush=True)

    dl = torch.utils.data.DataLoader(sets["train"], batch_size=tcfg["batch_size"], shuffle=True, drop_last=True,
                                     num_workers=tcfg["num_workers"], pin_memory=dev.type == "cuda", persistent_workers=tcfg["num_workers"] > 0)
    steps_per_epoch = len(dl)
    total_steps = tcfg["epochs"] * steps_per_epoch
    aug_cfg = AugConfig()
    fs = dcfg["fs"]
    hist_path = exp / "training_history.csv"

    for epoch in range(start_epoch, tcfg["epochs"]):
        model.train()
        t0 = time.time()
        agg = {}
        for it, b in enumerate(dl):
            step = epoch * steps_per_epoch + it
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, tcfg["warmup_epochs"] * steps_per_epoch, tcfg["lr"])
            x, skin, qf, dt, hr, grp = (b[k].to(dev, non_blocking=True) for k in ("x", "skin", "qf", "dt", "hr", "group"))
            B = x.shape[0]
            x_aug = physical_augment(x, aug_cfg) if cfg["augment"]["enabled"] else x
            xx, ss, qq, dd = torch.cat([x, x_aug]), torch.cat([skin, skin]), torch.cat([qf, qf]), torch.cat([dt, dt])
            with torch.autocast(dev.type, dtype=adt, enabled=amp != "off"):
                out = model(xx, ss, qq, dd)
            bvp = out["bvp"].float()
            Pall = power_spectrum(bvp, fs, bpm)
            L = hr_losses(Pall, bvp, torch.cat([hr, hr]), torch.cat([grp, grp]), bpm, fs, lcfg)
            l_cons = symmetric_kl(Pall[:B].detach(), Pall[B:])
            ns = max(B // 4, 2)
            xs, ks, qs = shuffle_time(x[:ns], skin[:ns], qf[:ns])
            with torch.autocast(dev.type, dtype=adt, enabled=amp != "off"):
                o2 = model(xs, ks, qs, dt[:ns])
            l_shuf = shuffle_penalty(power_spectrum(o2["bvp"].float(), fs, bpm), hr[:ns], bpm)
            loss = (L["per"] + lcfg["lambda_group"] * L["group"] + lcfg["lambda_consistency"] * l_cons
                    + lcfg["lambda_phys"] * L["phys"] + lcfg["lambda_shuffle"] * l_shuf)
            if not torch.isfinite(loss):
                print("non-finite loss, skipping batch", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            if not torch.isfinite(gn):
                print("non-finite gradient, skipping step", flush=True)
                opt.zero_grad(set_to_none=True); scaler.update()
                continue
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            for k, v in dict(loss=loss, spectral=L["spectral"], hr=L["hr"], cons=l_cons, group=L["group"], phys=L["phys"], shuf=l_shuf, gn=gn).items():
                agg.setdefault(k, []).append(float(v))
            agg.setdefault("win_mae", []).append(float((L["hr_hat"][:B] - hr).abs().mean()))
        # ---------------------------------------------- validation (recording level)
        dfw, S = predict_windows(model, sets["val"], dev, bpm, fs, amp=amp != "off")
        rec = aggregate_recordings(dfw, S, sets["val"].tab, bpm_np)
        m = hr_metrics(rec.hr_est.values, rec.hr_ref.values, groups=rec.subject.values, n_boot=0)
        vmae = m["mae"]
        row = dict(epoch=epoch, lr=opt.param_groups[0]["lr"], time_s=round(time.time() - t0, 1), **{f"train_{k}": float(np.mean(v)) for k, v in agg.items()},
                   val_mae=vmae, val_rmse=m["rmse"], val_pearson=m["pearson"], val_within5=m["within5_pct"], val_n=m["n_covered"])
        append_history_csv(hist_path, row)
        improved = vmae < best - 1e-6
        if improved:
            best, bad = vmae, 0
        else:
            bad += 1
        st = make_state(model, opt, None, scaler, epoch, best, dict(bad=bad), mcfg.to_dict(), signature, extra=dict(noise=noise))
        ck.save_latest(st)
        if improved:
            ck.save_best(st)
        print(f"ep {epoch:3d} {row['time_s']:5.0f}s loss {row['train_loss']:.3f} spec {row['train_spectral']:.3f} win_mae {row['train_win_mae']:.1f} | "
              f"val MAE {vmae:.2f} r {m['pearson']:.2f} within5 {m['within5_pct']:.0f}%{' *' if improved else ''}", flush=True)
        if bad >= tcfg["patience"]:
            print(f"early stopping (no val improvement for {bad} epochs)", flush=True)
            break
    atomic_save(torch.load(exp / "best.pt", weights_only=False)["model"], exp / "repphys_unfused.pt")
    atomic_save(opt.state_dict(), exp / "optimizer_state.pt")
    print(f"done. best val MAE {best:.2f}; experiment dir {exp}", flush=True)


if __name__ == "__main__":
    main()
