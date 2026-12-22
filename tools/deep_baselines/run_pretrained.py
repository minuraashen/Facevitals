"""Zero-shot benchmark of pretrained deep rPPG models (rPPG-Toolbox).

TO PORT (research branch): main() below still reads the SP Cup organizer manifest, which this branch must not use.
Keep the model wrappers (build/load/prepare/infer) and point main() at facevitals.datasets + the degraded traces/
videos of tools/run_benchmark.py, following the leakage rule in docs/research_plan.md §4.3. Original description:


Benchmark only: nothing here is used by facevitals/, process_round1.py or the app. Runs in a separate Python
environment with PyTorch (requirements: tools/deep_baselines/requirements-deep.txt) and needs a local clone of
rPPG-Toolbox (https://github.com/ubicomplab/rPPG-Toolbox, Responsible AI Licence) in external/rPPG-Toolbox.
The models and checkpoints are used unchanged; nothing is trained or tuned on our data.

Protocol (fixed before running):
- Recordings: every SRMC_N + SRMC_AB recording with a reference (238 train + 55 test), baseline condition.
- Face crop: our own front end's per-frame face box (cache/traces/base, MediaPipe landmarks; the same face
  detection as our pipeline and the textbook baselines), made square and enlarged 1.5x around its centre
  (rPPG-Toolbox LARGE_BOX_COEF). Deviation from the toolbox default (Haar box from the first frame only):
  our clips include exercise and head motion, so a tracked box gives the models their best chance.
- Frames are decoded with facevitals.video.iter_frames (rotation applied, >30 fps box-averaged) and resampled
  to 30 fps on the true timestamps, the rate all checkpoints were trained at.
- Everything else follows each model's rPPG-Toolbox inference config (configs/infer_configs/PURE_UBFC-rPPG_*):
  resize (INTER_AREA), data type (DiffNormalized / Standardized / Raw) over the whole clip, chunk length,
  frame depth, appended last frame, output normalisation.
- HR: rPPG-Toolbox post-processing over the whole clip: cumsum (if the label type is DiffNormalized),
  detrend (lambda 100), 1st-order Butterworth 0.6-3.3 Hz, periodogram peak in 0.6-3.3 Hz (36-198 bpm).
- Checkpoints: trained on PURE (primary) and on UBFC-rPPG.

Usage (vision_env or any env with torch):
  python tools/deep_baselines/run_pretrained.py [--limit N] [--videos id ...] [--device cuda]
Writes outputs/eval/deep/deep_clips.csv (one row per recording and model) and outputs/eval/deep/bvp/*.npz.
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.signal
import torch
from scipy.sparse import spdiags

REPO = Path(__file__).resolve().parents[2]
TBX = REPO / "external" / "rPPG-Toolbox"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TBX))
sys.modules.setdefault("neurokit2", types.ModuleType("neurokit2"))   # imported by FactorizePhys/FSAM.py, unused at inference

from facevitals.video import iter_frames  # noqa: E402

FS = 30.0
OUT = REPO / "outputs" / "eval" / "deep"

# name: (size, data types, label type, chunk, layout, checkpoint stem)   from configs/infer_configs/PURE_UBFC-rPPG_*.yaml
MODELS = {
    "DeepPhys":      (72, ["DiffNormalized", "Standardized"], "DiffNormalized", 180, "NDCHW", "DeepPhys"),
    "PhysNet":       (72, ["DiffNormalized"], "DiffNormalized", 128, "NCDHW", "PhysNet_DiffNormalized"),
    "TS-CAN":        (72, ["DiffNormalized", "Standardized"], "DiffNormalized", 180, "NDCHW", "TSCAN"),
    "EfficientPhys": (72, ["Standardized"], "DiffNormalized", 180, "NDCHW", "EfficientPhys"),
    "PhysFormer":    (128, ["DiffNormalized"], "DiffNormalized", 160, "NCDHW", "PhysFormer_DiffNormalized"),
    "FactorizePhys": (72, ["Raw"], "Standardized", 160, "NCDHW", "FactorizePhys_FSAM_Res"),
    "RhythmFormer":  (128, ["Standardized"], "Standardized", 160, "NDCHW", "RhythmFormer"),
}
TRAINED_ON = ["PURE", "UBFC-rPPG"]


def build(name: str, device):
    size, _, _, chunk, _, _ = MODELS[name]
    if name == "DeepPhys":
        from neural_methods.model.DeepPhys import DeepPhys
        return DeepPhys(img_size=size)
    if name == "PhysNet":
        from neural_methods.model.PhysNet import PhysNet_padding_Encoder_Decoder_MAX
        return PhysNet_padding_Encoder_Decoder_MAX(frames=chunk)
    if name == "TS-CAN":
        from neural_methods.model.TS_CAN import TSCAN
        return TSCAN(frame_depth=10, img_size=size)
    if name == "EfficientPhys":
        from neural_methods.model.EfficientPhys import EfficientPhys
        return EfficientPhys(frame_depth=10, img_size=size)
    if name == "PhysFormer":
        from neural_methods.model.PhysFormer import ViT_ST_ST_Compact3_TDC_gra_sharp
        return ViT_ST_ST_Compact3_TDC_gra_sharp(image_size=(chunk, size, size), patches=(4,) * 3, dim=96, ff_dim=144,
                                                 num_heads=4, num_layers=12, dropout_rate=0.1, theta=0.7)
    if name == "FactorizePhys":
        from neural_methods.model.FactorizePhys.FactorizePhys import FactorizePhys
        md = dict(FRAME_NUM=chunk, MD_TYPE="NMF", MD_FSAM=False, MD_TRANSFORM="T_KAB", MD_S=1, MD_R=1, MD_STEPS=4,
                  MD_INFERENCE=True, MD_RESIDUAL=True)
        return FactorizePhys(frames=chunk, md_config=md, in_channels=3, dropout=0.1, device=device)
    if name == "RhythmFormer":
        from neural_methods.model.RhythmFormer import RhythmFormer
        return RhythmFormer()
    raise ValueError(name)


def load(name: str, trained_on: str, device):
    m = build(name, device)
    sd = torch.load(TBX / "final_model_release" / f"{trained_on}_{MODELS[name][5]}.pth", map_location="cpu")
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    strict = name != "FactorizePhys"                       # the toolbox itself loads FactorizePhys with strict=False
    missing = m.load_state_dict(sd, strict=strict)
    return m.to(device).eval(), missing


# ---- rPPG-Toolbox preprocessing (dataset/data_loader/BaseLoader.py), unchanged ----
def diff_normalize(d):
    out = (d[1:] - d[:-1]) / (d[1:] + d[:-1] + 1e-7)
    out = out / np.std(out)
    out = np.concatenate([out, np.zeros_like(out[:1])], 0)
    out[np.isnan(out)] = 0
    return out.astype(np.float32)


def standardize(d):
    d = (d - np.mean(d)) / np.std(d)
    d[np.isnan(d)] = 0
    return d.astype(np.float32)


# ---- rPPG-Toolbox post-processing (evaluation/post_process.py), unchanged ----
def detrend(x, lam):
    n = len(x)
    H = np.identity(n)
    D = spdiags(np.array([np.ones(n), -2 * np.ones(n), np.ones(n)]), np.array([0, 1, 2]), n - 2, n).toarray()
    return np.dot(H - np.linalg.inv(H + lam ** 2 * D.T @ D), x)


def hr_fft(pred, diff_flag, fs=FS, lo=0.6, hi=3.3):
    p = detrend(np.cumsum(pred), 100) if diff_flag else detrend(pred, 100)
    b, a = scipy.signal.butter(1, [lo / fs * 2, hi / fs * 2], btype="bandpass")
    p = scipy.signal.filtfilt(b, a, np.double(p))
    nfft = 1 << (len(p) - 1).bit_length()
    f, pxx = scipy.signal.periodogram(p[None], fs=fs, nfft=nfft, detrend=False)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(pxx[0][m])] * 60), p


def square_box(b, W, H, coef=1.5):
    x, y, w, h = b
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * coef
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    return x0, y0, int(min(W, cx + s / 2)), int(min(H, cy + s / 2))


def face_frames(path: str, cache: Path):
    """Decode, crop with our tracked box, resize to 72 and 128, resample to 30 fps. Returns {size: [T,S,S,3] float32}."""
    c = np.load(cache, allow_pickle=True)
    boxes, ok = c["box"], c["face_ok"].astype(bool)
    ts, crops = [], {72: [], 128: []}
    last = None
    for i, (t, f) in enumerate(iter_frames(path)):
        if i >= len(boxes):
            break
        H, W = f.shape[:2]
        b = boxes[i]
        if ok[i] and np.all(np.isfinite(b)) and b[2] > 8 and b[3] > 8:
            last = square_box(b, W, H)
        if last is None:                                    # no face yet: skip the frame
            continue
        x0, y0, x1, y1 = last
        crop = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        for s in crops:
            crops[s].append(cv2.resize(crop, (s, s), interpolation=cv2.INTER_AREA))
        ts.append(t)
    ts = np.asarray(ts)
    grid = np.arange(ts[0], ts[-1], 1.0 / FS)
    j = np.clip(np.searchsorted(ts, grid) - 1, 0, len(ts) - 2)
    w = ((grid - ts[j]) / np.maximum(ts[j + 1] - ts[j], 1e-6))[:, None, None, None]
    out = {}
    for s in list(crops):
        a = np.stack(crops.pop(s))                          # uint8: 1/4 of float32
        o = np.empty((len(grid), s, s, 3), np.float32)
        for b in range(0, len(grid), 256):                  # blockwise: no full-size float64 temporaries
            jj, ww = j[b:b + 256], w[b:b + 256]
            o[b:b + 256] = a[jj] * (1 - ww) + a[jj + 1] * ww
        out[s] = o
        del a
    return out


def prepare(name: str, frames: dict) -> np.ndarray:
    size, dtypes, _, _, _, _ = MODELS[name]
    v = frames[size]
    if dtypes == ["Raw"]:
        return v
    parts = [{"DiffNormalized": diff_normalize, "Standardized": standardize}[t](v) for t in dtypes]
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)       # T,H,W,C


@torch.no_grad()
def infer(name: str, model, data: np.ndarray, device) -> np.ndarray:
    _, _, _, chunk, layout, _ = MODELS[name]
    n = len(data) // chunk
    preds = []
    for k in range(n):
        x = torch.from_numpy(data[k * chunk:(k + 1) * chunk]).to(device)    # D,H,W,C
        if layout == "NDCHW":
            x = x.permute(0, 3, 1, 2)[None]                                  # 1,D,C,H,W
        else:
            x = x.permute(3, 0, 1, 2)[None]                                  # 1,C,D,H,W
        x = x.contiguous()
        if name in ("DeepPhys", "TS-CAN"):
            y = model(x.reshape(-1, *x.shape[2:]))
        elif name == "EfficientPhys":
            x = x.reshape(-1, *x.shape[2:])
            y = model(torch.cat([x, x[-1:]], 0))
        elif name == "PhysNet":
            y = model(x)[0]
        elif name == "PhysFormer":
            y = model(x, 2.0)[0]
        elif name == "FactorizePhys":
            y = model(torch.cat([x, x[:, :, -1:]], 2))[0]
            y = (y - y.mean()) / y.std()
        elif name == "RhythmFormer":
            y = model(x)
            y = (y - y.mean(-1, keepdim=True)) / y.std(-1, keepdim=True)
        preds.append(y.reshape(-1).float().cpu().numpy()[:chunk])
    return np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    dev = torch.device(a.device)
    m = pd.read_csv(REPO / "Dataset" / "subjects_manifest.csv")
    sp = pd.read_csv(REPO / "config" / "splits_round1.csv")
    m = m[(m.has_video == 1) & (m.has_gt == 1)].drop(columns=["split"], errors="ignore").merge(sp, on="split_group")
    m = m[[(REPO / "cache" / "traces" / "base" / f"{v}.npz").exists() for v in m.video_id]]
    if a.videos:
        m = m[m.video_id.isin(a.videos)]
    if a.limit:
        m = m.head(a.limit)
    models = {}
    for name in a.models:
        for tr in TRAINED_ON:
            models[(name, tr)], info = load(name, tr, dev)
            print(f"loaded {tr} {name}: {sum(p.numel() for p in models[(name, tr)].parameters()):,} params"
                  + ("" if MODELS[name] and not getattr(info, "missing_keys", None) else f" (missing {len(info.missing_keys)})"),
                  flush=True)
    (OUT / "bvp").mkdir(parents=True, exist_ok=True)
    out_csv = OUT / "deep_clips.csv"
    done = set(pd.read_csv(out_csv).video_id) if out_csv.exists() and not a.videos else set()
    t0 = time.time()
    for k, r in enumerate(m.itertuples(), 1):
        if r.video_id in done:
            continue
        rows, bvp = [], {}
        try:
            fr = face_frames(str(REPO / "Dataset" / r.path), REPO / "cache" / "traces" / "base" / f"{r.video_id}.npz")
            for name in a.models:
                data = prepare(name, fr)                     # once per model, shared by both checkpoints
                for tr in TRAINED_ON:
                    t1 = time.time()
                    pred = infer(name, models[(name, tr)], data, dev)
                    hr, sig = hr_fft(pred, MODELS[name][2] == "DiffNormalized")
                    bvp[f"{tr}|{name}"] = sig.astype(np.float32)
                    rows.append(dict(video_id=r.video_id, split=r.split, split_group=r.split_group, group=r.group,
                                     pr_bpm=r.pr_bpm, model=name, trained_on=tr, hr=hr, n_frames=len(pred),
                                     infer_s=time.time() - t1))
                del data
        except Exception as e:                               # one bad file never stops the batch
            print(f"[{k}/{len(m)}] FAIL {r.video_id}: {e!r}", flush=True)
            continue
        finally:
            fr = None
        np.savez_compressed(OUT / "bvp" / f"{r.video_id}.npz", **bvp)
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        s = " ".join(f"{x['model']}/{x['trained_on'][:4]}={x['hr']:.0f}" for x in rows if x["trained_on"] == "PURE")
        print(f"[{k}/{len(m)} {time.time() - t0:.0f}s] {r.video_id} ref={r.pr_bpm:g} {s}", flush=True)


if __name__ == "__main__":
    main()
