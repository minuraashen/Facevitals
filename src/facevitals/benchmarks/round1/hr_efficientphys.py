"""Experiment P2-5 (D56): one frozen pretrained EfficientPhys-C (rPPG-Toolbox PURE checkpoint).

    python -m facevitals.benchmarks.round1.hr_efficientphys --stage ubfc              # stage 2 gate
    python -m facevitals.benchmarks.round1.hr_efficientphys --stage srmc --split train
    python -m facevitals.benchmarks.round1.hr_efficientphys --stage srmc --split val

Research harness only (no runtime integration). The model class and the HR post-processing are
imported from the pinned toolbox clone in ``outputs/external/rPPG-Toolbox`` (not in Git; nothing
copied); the run refuses if the commit or checkpoint hash differs. Weights are frozen: no
training, checkpoint choice, threshold or preprocessing sweep.

EP-REL, released preprocessing (official infer config PURE_UBFC-rPPG_EFFICIENTPHYS.yaml): Haar on
the first frame, box x 1.5, crop, INTER_AREA 72 x 72, whole-clip z-score, 180-frame chunks in
batches of 4 (flattened, last frame duplicated for the model's ``torch.diff``), ``eval()``; HR by
the toolbox's whole-clip post-processing (cumsum, detrend lambda 100, order-1 0.6-3.3 Hz filtfilt,
periodogram peak). Offline only: it uses whole-clip statistics and future frames.
EP-BW, the bounded-window adaptation (a distinct implementation): 10 s windows every 1 s, window
z-score, the same post-processing inside the window, clip = median of window HRs.
Sampling on SRMC: crops resampled on timestamps to a uniform 30 Hz grid (interface only; it cannot
restore information missing at 20 fps or in the 10 fps C5 encodes).
Rules: D56 (fixed). Labels are used for scoring only; the spent SRMC test split is never used.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd

TOOLBOX = Path("outputs/external/rPPG-Toolbox").resolve()  # absolute: the parity check changes cwd
COMMIT = "b7500b848f84ad7f86e277b4612563b69f4f88f9"
CKPT = "final_model_release/PURE_EfficientPhys.pth"
CKPT_SHA256 = "e65a962e07bcac32a668e6acb9f8ed43cdb1b01cfb97262654dc5b55c0cf3a49"
FS, CHUNK, BATCH, DEPTH, SIZE, BOX_COEF = 30.0, 180, 4, 10, 72, 1.5
WIN, STEP = 300, 30  # 10 s windows, 1 s updates at 30 Hz
OUT_ROOT = Path("outputs/benchmarks/hr_efficientphys")
D55_RUNS = {"train": Path("outputs/benchmarks/hr_2sr/20261202-180213-srmc-train"),
            "val": Path("outputs/benchmarks/hr_2sr/20261202-181604-srmc-val")}
CONDITIONS = ["baseline", "c4_vga", "c4_qvga", "c5"]


# ---------------------------------------------------------------- toolbox (pinned, imported by path)
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_toolbox() -> dict:
    head = subprocess.run(["git", "-C", str(TOOLBOX), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    sha = _sha256(TOOLBOX / CKPT)
    if head != COMMIT or sha != CKPT_SHA256:
        raise RuntimeError(f"toolbox not at the pinned commit / checkpoint (HEAD {head}, sha256 {sha})")
    return {"toolbox_commit": head, "checkpoint": CKPT, "checkpoint_sha256": sha}


def _module(name: str, rel: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLBOX / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model():
    import torch

    mod = _module("tb_efficientphys", "neural_methods/model/EfficientPhys.py")
    net = mod.EfficientPhys(frame_depth=DEPTH, img_size=SIZE)
    sd = torch.load(TOOLBOX / CKPT, map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)
    net.eval()
    return net


def post_process() -> ModuleType:
    return _module("tb_post_process", "evaluation/post_process.py")


# ---------------------------------------------------------------- released preprocessing (BaseLoader)
def haar_box(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """BaseLoader.face_detection, backend HC, larger box x 1.5; (x, y, w, h) as ints, faces found."""
    import cv2

    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    zone = det.detectMultiScale(rgb[:, :, :3].astype(np.uint8))
    if len(zone) < 1:
        box = [0, 0, rgb.shape[0], rgb.shape[1]]  # as released (rows / cols order kept)
    elif len(zone) >= 2:
        box = list(zone[int(np.argmax(zone[:, 2]))])
    else:
        box = list(zone[0])
    box = [max(0, box[0] - (BOX_COEF - 1.0) / 2 * box[2]), max(0, box[1] - (BOX_COEF - 1.0) / 2 * box[3]),
           BOX_COEF * box[2], BOX_COEF * box[3]]
    return np.asarray(box, dtype="int"), len(zone)


def crop_resize(rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
    import cv2

    x, y, w, h = (int(v) for v in box)
    f = rgb[max(y, 0):min(y + h, rgb.shape[0]), max(x, 0):min(x + w, rgb.shape[1])]
    return cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    x = x - np.mean(x)
    x = x / np.std(x)
    x[np.isnan(x)] = 0
    return x


def read_crops(video: str, condition: str = "baseline", fixed_box: np.ndarray | None = None) -> dict:
    """Decode, (C4 resize), Haar box from the first frame (or ``fixed_box``), crop + resize every frame."""
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.degradation.simulate import resize_c4

    cv2.setNumThreads(1)
    crops, ts, box, faces, t_pre = [], [], fixed_box, -1, 0.0
    with VideoFileSource(video) as src:
        for f in src:
            t0 = time.perf_counter()
            rgb = np.asarray(f.rgb)
            if condition.startswith("c4_"):
                rgb, _ = resize_c4(rgb, condition[3:])
            if box is None:
                box, faces = haar_box(rgb)
            crops.append(crop_resize(rgb, box))
            ts.append(f.timestamp_s)
            t_pre += time.perf_counter() - t0
    return {"crops": np.stack(crops) if crops else np.zeros((0, SIZE, SIZE, 3), np.uint8),
            "t": np.asarray(ts, float), "box": box, "faces": faces, "pre_ms_per_frame": 1e3 * t_pre / max(1, len(ts))}


def resample_uniform_30(crops: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation of the crops onto t0 + k / 30 s (D56 sampling rule)."""
    if crops.shape[0] < 2:
        return crops.astype(np.float32)
    k = int(np.floor((t[-1] - t[0]) * FS + 1e-9)) + 1
    g = t[0] + np.arange(k) / FS
    i = np.clip(np.searchsorted(t, g, side="right") - 1, 0, len(t) - 2)
    w = ((g - t[i]) / np.maximum(t[i + 1] - t[i], 1e-12)).clip(0, 1)[:, None, None, None].astype(np.float32)
    c = crops.astype(np.float32)
    return (1 - w) * c[i] + w * c[i + 1]


# ---------------------------------------------------------------- inference
def _forward(net, frames: np.ndarray) -> np.ndarray:
    """One toolbox test batch: frames (N*D, 72, 72, 3) -> pulse-derivative (N*D,)."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(np.transpose(np.float32(frames), (0, 3, 1, 2))))
    x = x[: x.shape[0] // DEPTH * DEPTH]
    x = torch.cat((x, x[-1:]), 0)  # the extra frame for the model's torch.diff
    with torch.no_grad():
        return net(x).numpy().reshape(-1).astype(np.float64)


def forward_chunks(net, x: np.ndarray) -> np.ndarray:
    """Released: 180-frame chunks (remainder dropped), batches of 4 chunks flattened."""
    n = x.shape[0] // CHUNK
    out = [_forward(net, x[b * CHUNK:min(b + BATCH, n) * CHUNK]) for b in range(0, n, BATCH)]
    return np.concatenate(out) if out else np.zeros(0)


def hr_from_pred(pp: ModuleType, pred: np.ndarray, fs: float = FS) -> float:
    """The prediction half of the toolbox's calculate_metric_per_video (diff_flag, bandpass, FFT)."""
    from scipy.signal import butter, filtfilt

    p = pp._detrend(np.cumsum(pred), 100)
    b, a = butter(1, [0.6 / fs * 2, 3.3 / fs * 2], btype="bandpass")
    return float(pp._calculate_fft_hr(filtfilt(b, a, np.double(p)), fs=fs))


def ep_rel(net, pp, x: np.ndarray) -> tuple[float, np.ndarray]:
    pred = forward_chunks(net, standardize(x))
    return (hr_from_pred(pp, pred) if pred.size >= CHUNK else float("nan")), pred


def ep_bw(net, pp, x: np.ndarray) -> tuple[float, list[float]]:
    """Bounded windows: only frames [e - WIN, e) are used for the output at e."""
    hrs = [hr_from_pred(pp, _forward(net, standardize(x[e - WIN:e]))) for e in range(WIN, x.shape[0] + 1, STEP)]
    return (float(np.median(hrs)) if hrs else float("nan")), hrs


# ---------------------------------------------------------------- stage 2: UBFC reproduction
def _ubfc_clip(job: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    cid, video, gt, ref_bpm = job
    net, pp = load_model(), post_process()
    d = read_crops(video)
    x = d["crops"].astype(np.float64)
    bvp = np.asarray([float(v) for v in Path(gt).read_text().split("\n")[0].split()])
    diff = np.diff(bvp)
    lab = np.append(diff / np.std(diff), 0.0)
    lab[np.isnan(lab)] = 0
    hr_rel, pred = ep_rel(net, pp, x)
    hr_rel2, pred2 = ep_rel(net, pp, x)
    label = lab[: pred.size]
    hr_label, hr_pred_tb, _, _ = pp.calculate_metric_per_video(pred, label, fs=FS, diff_flag=True,
                                                              use_bandpass=True, hr_method="FFT")
    hr_bw, _ = ep_bw(net, pp, x)
    xs = resample_uniform_30(d["crops"], d["t"])
    hr_rel_s, _ = ep_rel(net, pp, xs)
    hr_bw_s, _ = ep_bw(net, pp, xs)
    dt = np.diff(d["t"])
    return {"clip_id": cid, "frames": len(d["t"]), "gt_samples": bvp.size, "chunks": pred.size // CHUNK,
            "measured_fps": float(1 / np.median(dt)) if dt.size else np.nan, "haar_faces": d["faces"],
            "hr_label_toolbox": float(hr_label), "ref_device_median": ref_bpm,
            "EP-REL": hr_rel, "EP-REL_toolbox_fn": float(hr_pred_tb), "EP-REL_rerun_maxdiff": float(
                np.max(np.abs(pred - pred2))) if pred.size else 0.0, "EP-REL_rerun_hr": hr_rel2,
            "EP-BW": hr_bw, "EP-REL+S": hr_rel_s, "EP-BW+S": hr_bw_s}


def parity_baseloader(video: str, n: int = 360) -> dict:
    """Check (3): our crop / resize / z-score / chunking vs the toolbox's own BaseLoader (stubbed
    imports it does not need here; cwd set for its relative cascade path)."""
    import types

    from facevitals.acquisition import VideoFileSource

    frames = []
    with VideoFileSource(video) as src:
        for f in src:
            frames.append(np.asarray(f.rgb))
            if len(frames) == n:
                break
    frames = np.stack(frames)
    for m in ("unsupervised_methods", "unsupervised_methods.methods", "unsupervised_methods.utils"):
        sys.modules.setdefault(m, types.ModuleType(m))
    sys.modules["unsupervised_methods.methods"].POS_WANG = None
    sys.modules["unsupervised_methods"].methods = sys.modules["unsupervised_methods.methods"]
    sys.modules["unsupervised_methods"].utils = sys.modules["unsupervised_methods.utils"]
    root, cwd = TOOLBOX.resolve(), os.getcwd()
    sys.path.insert(0, str(root))
    try:
        os.chdir(root)
        BaseLoader = _module("tb_baseloader", "dataset/data_loader/BaseLoader.py").BaseLoader
        bl = BaseLoader.__new__(BaseLoader)
        theirs = BaseLoader.standardized_data(bl.crop_face_resize(frames, True, "HC", True, BOX_COEF, False, 30,
                                                                  False, SIZE, SIZE))
        tb_box = bl.face_detection(frames[0], "HC", True, BOX_COEF)
        chunks, _ = bl.chunk(theirs, np.zeros(len(theirs)), CHUNK)
    finally:
        os.chdir(cwd)
        sys.path.remove(str(root))
    box, _ = haar_box(frames[0])
    ours = standardize(np.stack([crop_resize(f, box) for f in frames]))
    ours_chunks = [ours[i * CHUNK:(i + 1) * CHUNK] for i in range(len(ours) // CHUNK)]
    return {"box_ours": box.tolist(), "box_toolbox": np.asarray(tb_box, dtype="int").tolist(),
            "max_abs_diff": float(np.max(np.abs(ours - theirs))),
            "chunks_equal": bool(len(chunks) == len(ours_chunks) and all(np.array_equal(a, b) for a, b in
                                                                         zip(chunks, ours_chunks, strict=True)))}


def hr_conversion_check(pp) -> dict:
    """Check (4): a synthetic pulse first difference at 30 Hz through the imported post-processing."""
    t = np.arange(int(60 * FS)) / FS
    errs = {}
    for bpm in (48, 60, 75, 90, 110, 130, 150, 170):
        s = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * np.sin(2 * np.pi * 2 * bpm / 60 * t + 0.4)
        errs[bpm] = abs(hr_from_pred(pp, np.append(np.diff(s), 0.0)) - bpm)
    return {"max_abs_err_bpm": float(max(errs.values())), "per_bpm": errs}


def causality_check(net, pp) -> dict:
    """EP-BW (i): frames after a window's end must not change that window's output."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(WIN + 3 * STEP, SIZE, SIZE, 3))
    _, a = ep_bw(net, pp, x)
    y = x.copy()
    y[WIN:] = rng.normal(size=y[WIN:].shape) * 5
    _, b = ep_bw(net, pp, y)
    return {"first_window_identical": bool(a[0] == b[0]), "later_windows_changed": bool(a[1] != b[1])}


def stage_ubfc(a) -> int:
    from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS
    from facevitals.datasets.records import read_manifest
    from facevitals.evaluation import paired_metrics

    meta = verify_toolbox()
    root = DATA_ROOTS["ubfc"]
    clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"
                    and r["clip_id"].startswith("D2_")), key=lambda r: r["clip_id"])
    clips = clips[: a.limit] if a.limit else clips
    jobs = [(c["clip_id"], str(root / c["video_path"]), str((root / c["video_path"]).parent / "ground_truth.txt"),
             float(c["hr_bpm"])) for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame(list(ex.map(_ubfc_clip, jobs)))
    net, pp = load_model(), post_process()
    par = parity_baseloader(jobs[0][1])
    conv = hr_conversion_check(pp)
    caus = causality_check(net, pp)
    y = per.hr_label_toolbox.to_numpy(float)
    m = {c: paired_metrics(per[c].to_numpy(float), y) for c in ("EP-REL", "EP-BW", "EP-REL+S", "EP-BW+S")}
    m_dev = {c: paired_metrics(per[c].to_numpy(float), per.ref_device_median.to_numpy(float))
             for c in ("EP-REL", "EP-BW")}
    checks = {
        "1_strict_load": True,  # load_model raises otherwise
        "2_rerun_identical": bool(per["EP-REL_rerun_maxdiff"].max() == 0.0),
        "3_baseloader_parity": bool(par["max_abs_diff"] <= 1e-6 and par["chunks_equal"]
                                    and par["box_ours"] == par["box_toolbox"]),
        "4_hr_conversion": bool(conv["max_abs_err_bpm"] <= 1.0),
        "4b_hr_fn_matches_toolbox": bool(np.allclose(per["EP-REL"], per["EP-REL_toolbox_fn"], atol=1e-9)),
        "5_reference": bool(m["EP-REL"]["mae"] <= 5.0 and m["EP-REL"]["pearson_r"] >= 0.80),
    }
    gate_rel = all(checks.values())
    bw_ok = bool(caus["first_window_identical"] and caus["later_windows_changed"]
                 and m["EP-BW"]["mae"] <= m["EP-REL"]["mae"] + 1.0 and m["EP-BW"]["mae"] <= 5.0)
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-ubfc-repro" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    gate = {"stage": "2 (UBFC reproduction, D56)", **meta, "clips": len(per), "checks": checks,
            "gate_ep_rel_pass": gate_rel, "ep_bw_verified": bw_ok and gate_rel, "baseloader_parity": par,
            "hr_conversion": conv, "causality": caus,
            "metrics_vs_toolbox_label": m, "metrics_vs_device_hr_median": m_dev,
            "external_reference": "toolbox paper Table 2, PURE -> UBFC-rPPG EfficientPhys-C MAE 2.07, MAPE 2.10 "
                                  "(42 subjects; here the 11 local ones)", "limit": a.limit}
    (out / "gate.json").write_text(json.dumps(gate, indent=2, default=str))
    pd.set_option("display.width", 250)
    print(per.drop(columns=["ref_device_median", "hr_label_toolbox"]).round(3).to_string(index=False), file=sys.stderr)
    print(json.dumps({k: gate[k] for k in ("checks", "gate_ep_rel_pass", "ep_bw_verified", "causality",
                                          "baseloader_parity")}, indent=1, default=str), file=sys.stderr)
    for c, v in m.items():
        print(f"{c}: MAE {v['mae']:.2f}  r {v['pearson_r']:.3f}  (vs toolbox label, n={v['n']})", file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0 if gate_rel else 1


# ---------------------------------------------------------------- D58: crop verification + crop-only check
R0_CFG = Path("configs/deployment/round1_classical.yaml")
MP_MAX_S = 10.0


def mp_first_target(video: str, max_s: float = MP_MAX_S) -> dict | None:
    """Runtime frontend (R0 config) until the first frame with a designated target (<= max_s)."""
    from facevitals.acquisition import VideoFileSource
    from facevitals.runtime import FrontendStage, load_config

    stage = FrontendStage.from_config(load_config(R0_CFG))
    try:
        with VideoFileSource(video) as src:
            t0 = None
            for k, f in enumerate(src):
                t0 = f.timestamp_s if t0 is None else t0
                if f.timestamp_s - t0 > max_s:
                    return None
                r, _ = stage.process(f)
                if r.target is not None:
                    return {"k": k, "t_s": f.timestamp_s - t0, "bbox": [float(v) for v in r.target.bbox_xywh],
                            "points": None if r.landmarks is None else np.asarray(r.landmarks.points, float)}
    finally:
        stage.close()
    return None


def mp_box(bbox_xywh) -> np.ndarray:
    """D58: square about the centre (side = max(w, h)), then the released x 1.5 expansion."""
    x, y, w, h = bbox_xywh
    side = max(w, h)
    b = [x + w / 2 - side / 2, y + h / 2 - side / 2, side, side]
    b = [max(0, b[0] - (BOX_COEF - 1.0) / 2 * b[2]), max(0, b[1] - (BOX_COEF - 1.0) / 2 * b[3]),
         BOX_COEF * b[2], BOX_COEF * b[3]]
    return np.asarray(b, dtype="int")


def _haar_zones(video: str) -> tuple[list, tuple]:
    import cv2

    from facevitals.acquisition import VideoFileSource

    with VideoFileSource(video) as src:
        rgb = np.asarray(next(iter(src)).rgb)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return [list(map(int, z)) for z in det.detectMultiScale(rgb[:, :, :3].astype(np.uint8))], rgb.shape[:2]


def _geometry_clip(job: tuple) -> dict:
    from facevitals.vision.tracking import iou_xywh

    cid, video = job
    zones, hw = _haar_zones(video)
    mp = mp_first_target(video)
    row = {"clip_id": cid, "frame_hw": list(hw), "haar_n": len(zones), "mp_found": mp is not None}
    if mp is None:
        return row | {"zones": zones}
    pts = mp["points"]
    pick = int(np.argmax([z[2] for z in zones])) if zones else -1
    det = []
    for j, (x, y, w, h) in enumerate(zones):
        inside = None if pts is None else float(np.mean((pts[:, 0] >= x) & (pts[:, 0] < x + w)
                                                        & (pts[:, 1] >= y) & (pts[:, 1] < y + h)))
        det.append({"box": [x, y, w, h], "released_pick": j == pick, "landmarks_inside": inside,
                    "iou_mp": float(iou_xywh([x, y, w, h], mp["bbox"]))})
    return row | {"mp_k": mp["k"], "mp_t_s": mp["t_s"], "mp_bbox": [round(v, 1) for v in mp["bbox"]],
                  "mp_landmarks": pts is not None, "detections": det}


def verdict_released_pick(g: dict) -> str:
    """D58 step-1 rule for one clip."""
    det = g.get("detections") or []
    pick = next((d for d in det if d["released_pick"]), None)
    if pick is None or pick["landmarks_inside"] is None:
        return "ambiguous"
    if pick["landmarks_inside"] >= 0.9:
        return "verified face"
    others = [d for d in det if not d["released_pick"] and (d["landmarks_inside"] or 0) >= 0.9]
    if pick["landmarks_inside"] < 0.1 and pick["iou_mp"] < 0.1 and others:
        return "verified non-face"
    return "ambiguous"


def _ubfc_d2(a) -> list[tuple]:
    from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS
    from facevitals.datasets.records import read_manifest

    root = DATA_ROOTS["ubfc"]
    clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"
                    and r["clip_id"].startswith("D2_")), key=lambda r: r["clip_id"])
    clips = clips[: a.limit] if a.limit else clips
    return [(c["clip_id"], str(root / c["video_path"]), str((root / c["video_path"]).parent / "ground_truth.txt"))
            for c in clips]


def stage_geometry(a) -> int:
    jobs = [(c, v) for c, v, _ in _ubfc_d2(a)]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        rows = list(ex.map(_geometry_clip, jobs))
    for r in rows:
        r["released_pick_verdict"] = verdict_released_pick(r)
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-ubfc-geometry" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    (out / "geometry.json").write_text(json.dumps({"stage": "D58 step 1 (no HR computed)", "clips": rows},
                                                  indent=2, default=str))
    for r in rows:
        print(r["clip_id"], "verdict:", r["released_pick_verdict"], "| mp k", r.get("mp_k"), "t",
              round(r.get("mp_t_s", float("nan")), 2), "bbox", r.get("mp_bbox"), file=sys.stderr)
        for d in r.get("detections", []):
            print("   ", d, file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _label_toolbox(gt: str) -> np.ndarray:
    bvp = np.asarray([float(v) for v in Path(gt).read_text().split("\n")[0].split()])
    diff = np.diff(bvp)
    lab = np.append(diff / np.std(diff), 0.0)
    lab[np.isnan(lab)] = 0
    return lab


def _crop_clip(job: tuple) -> dict:
    import torch

    from facevitals.vision.tracking import iou_xywh

    torch.set_num_threads(1)
    cid, video, gt = job
    net, pp = load_model(), post_process()
    lab = _label_toolbox(gt)
    row = {"clip_id": cid}
    d_rel = read_crops(video)
    hr, pred = ep_rel(net, pp, d_rel["crops"].astype(np.float64))
    row |= {"frames": len(d_rel["t"]), "chunks": pred.size // CHUNK, "haar_faces": d_rel["faces"],
            "box_rel": d_rel["box"].tolist(), "EP-REL": hr,
            "hr_label_toolbox": float(pp.calculate_metric_per_video(pred, lab[: pred.size], fs=FS)[0])}
    mp = mp_first_target(video)
    if mp is None:
        return row | {"mp_found": False, "EP-MP": float("nan")}
    box = mp_box(mp["bbox"])
    d_mp = read_crops(video, fixed_box=box)
    hr_mp, pred_mp = ep_rel(net, pp, d_mp["crops"].astype(np.float64))
    return row | {"mp_found": True, "mp_k": mp["k"], "mp_t_s": mp["t_s"], "box_mp": box.tolist(), "EP-MP": hr_mp,
                  "hr_label_toolbox_mp": float(pp.calculate_metric_per_video(pred_mp, lab[: pred_mp.size], fs=FS)[0]),
                  "iou_expanded_boxes": float(iou_xywh(d_rel["box"].tolist(), box.tolist())),
                  "side_ratio_mp_over_haar": float(box[2] / d_rel["box"][2]) if d_rel["box"][2] else float("nan")}


def stage_ubfc_crop(a) -> int:
    from facevitals.evaluation import paired_metrics

    meta = verify_toolbox()
    jobs = _ubfc_d2(a)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame(list(ex.map(_crop_clip, jobs)))
    y = per.hr_label_toolbox.to_numpy(float)
    m = {c: paired_metrics(per[c].to_numpy(float), y) for c in ("EP-REL", "EP-MP")}
    cov = int(np.isfinite(per["EP-MP"].to_numpy(float)).sum())
    gate = {"mae_le_5": bool(m["EP-MP"]["mae"] <= 5.0), "r_ge_0.80": bool(m["EP-MP"]["pearson_r"] >= 0.80),
            "coverage_all": cov == len(per)}
    per["err_EP-REL"] = per["EP-REL"] - per.hr_label_toolbox
    per["err_EP-MP"] = per["EP-MP"] - per.hr_label_toolbox
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-ubfc-crop" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    res = {"stage": "D58 step 2 (crop-only)", **meta, "clips": len(per), "coverage_ep_mp": cov, "gate": gate,
           "gate_pass": all(gate.values()), "label_same_for_both_crops": bool(
               np.allclose(per.hr_label_toolbox, per.get("hr_label_toolbox_mp", per.hr_label_toolbox),
                           equal_nan=True)), "metrics_vs_toolbox_label": m, "limit": a.limit}
    (out / "gate.json").write_text(json.dumps(res, indent=2, default=str))
    pd.set_option("display.width", 250)
    cols = ["clip_id", "frames", "chunks", "haar_faces", "mp_k", "iou_expanded_boxes", "side_ratio_mp_over_haar",
            "err_EP-REL", "err_EP-MP"]
    print(per[[c for c in cols if c in per]].round(2).to_string(index=False), file=sys.stderr)
    for c, v in m.items():
        print(f"{c}: MAE {v['mae']:.2f}  r {v['pearson_r']:.3f}  n={v['n']}", file=sys.stderr)
    print(json.dumps({k: res[k] for k in ("gate", "gate_pass", "coverage_ep_mp", "label_same_for_both_crops")}),
          f"wrote {out}", file=sys.stderr)
    return 0 if res["gate_pass"] else 1


# ---------------------------------------------------------------- D60: deployable path EP-DEP
MAX_GAP_S, MAX_HOLE_FRAC, WIN_S, UPDATE_S = 0.5, 0.1, 10.0, 1.0  # R0 buffer values / pipeline schedule


def diffnorm(x: np.ndarray) -> np.ndarray:
    """Toolbox DiffNormalized label transform (on whatever segment it is given)."""
    d = np.diff(np.asarray(x, float))
    out = np.append(d / np.std(d), 0.0)
    out[np.isnan(out)] = 0
    return out


def read_tracked(video: str, condition: str = "baseline") -> dict:
    """Runtime frontend (R0 config) on every frame: the designated target's box, squared and x 1.5
    (``mp_box``), crop + resize; frames without a target keep a zero crop and ``has`` False."""
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.degradation.simulate import resize_c4
    from facevitals.runtime import FrontendStage, load_config

    cv2.setNumThreads(1)
    stage = FrontendStage.from_config(load_config(R0_CFG))
    t, ep_, has, crops, boxes, t_crop = [], [], [], [], [], 0.0
    try:
        with VideoFileSource(video) as src:
            for f in src:
                if condition.startswith("c4_"):
                    small, _ = resize_c4(np.asarray(f.rgb), condition[3:])
                    f = dataclasses.replace(f, rgb=np.ascontiguousarray(small))
                r, _ = stage.process(f)
                t.append(f.timestamp_s)
                ep_.append(r.target_epoch)
                if r.target is None:
                    has.append(False)
                    crops.append(np.zeros((SIZE, SIZE, 3), np.uint8))
                    boxes.append(None)
                    continue
                t1 = time.perf_counter()
                boxes.append(mp_box(r.target.bbox_xywh))
                crops.append(crop_resize(np.asarray(f.rgb), boxes[-1]))
                t_crop += time.perf_counter() - t1
                has.append(True)
    finally:
        stage.close()
    return {"t": np.asarray(t, float), "epoch": np.asarray(ep_), "has": np.asarray(has, bool),
            "crops": np.stack(crops) if crops else np.zeros((0, SIZE, SIZE, 3), np.uint8),
            "boxes": boxes, "crop_ms_per_frame": 1e3 * t_crop / max(1, int(np.sum(has)))}


def _on_grid(values: np.ndarray, tt: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Linear interpolation of per-frame arrays (n, ...) at times tt onto grid g (held at the ends)."""
    i = np.clip(np.searchsorted(tt, g, side="right") - 1, 0, max(0, len(tt) - 2))
    if len(tt) < 2:
        return np.repeat(values[:1].astype(np.float64), len(g), 0)
    w = ((g - tt[i]) / np.maximum(tt[i + 1] - tt[i], 1e-12)).clip(0, 1)
    w = w.reshape((-1,) + (1,) * (values.ndim - 1))
    v = values.astype(np.float64)
    return (1 - w) * v[i] + w * v[i + 1]


def dep_window(t, epoch, has, crops, te: float) -> tuple[np.ndarray | None, str, np.ndarray]:
    """EP-DEP window ending at te: only frames with te - 10 s <= t < te. Returns (grid crops or None,
    reason, the grid)."""
    g = te - WIN_S + np.arange(WIN) / FS
    sel = (t >= te - WIN_S) & (t < te)
    if not sel.any():
        return None, "empty", g
    hs = has[sel]
    if (1 - hs.mean()) > MAX_HOLE_FRAC:
        return None, "holes", g
    tt = t[sel][hs]
    if len(set(epoch[sel][hs].tolist())) != 1:
        return None, "epoch_change", g
    edges = np.concatenate(([tt[0] - (te - WIN_S)], np.diff(tt), [te - tt[-1]]))
    if edges.max() > MAX_GAP_S:
        return None, "gap", g
    return _on_grid(crops[sel][hs], tt, g), "", g


def ep_dep(net, pp, d: dict, bvp: np.ndarray | None = None) -> dict:
    """Clip HR = median of the valid window HRs; with ``bvp`` (one sample per frame) also the
    timestamp-matched window labels."""
    t = d["t"]
    hrs, labs, reasons = [], [], []
    if t.size:
        te = t[0] + WIN_S
        while te <= t[-1] + 1e-9:
            x, why, g = dep_window(t, d["epoch"], d["has"], d["crops"], te)
            reasons.append(why)
            if x is not None:
                hrs.append(hr_from_pred(pp, _forward(net, standardize(x))))
                if bvp is not None:
                    sel = (t >= te - WIN_S) & (t < te)
                    labs.append(hr_from_pred(pp, diffnorm(_on_grid(bvp[: t.size][sel], t[sel], g))))
            te += UPDATE_S
    return {"hr": float(np.median(hrs)) if hrs else float("nan"), "windows": len(reasons), "valid": len(hrs),
            "label": float(np.median(labs)) if labs else float("nan"),
            "reasons": {r: reasons.count(r) for r in set(reasons) if r}}


def windows_index(net, pp, crops: np.ndarray, bvp: np.ndarray) -> tuple[float, float]:
    """W0 / W1: 300-frame windows every 30 frames on the frame index (30 Hz convention)."""
    hrs, labs = [], []
    for e in range(WIN, crops.shape[0] + 1, STEP):
        hrs.append(hr_from_pred(pp, _forward(net, standardize(crops[e - WIN:e].astype(np.float64)))))
        labs.append(hr_from_pred(pp, diffnorm(bvp[e - WIN:e])))
    return (float(np.median(hrs)) if hrs else float("nan")), (float(np.median(labs)) if labs else float("nan"))


def no_future_check(net, pp, d: dict) -> dict:
    """D60 check (1) on a real clip: frames at or after te do not affect the window ending at te."""
    te = d["t"][0] + WIN_S + 3 * UPDATE_S
    x0, _, _ = dep_window(d["t"], d["epoch"], d["has"], d["crops"], te)
    late = d["t"] >= te
    rng = np.random.default_rng(0)
    c2 = d["crops"].copy()
    c2[late] = rng.integers(0, 255, c2[late].shape, dtype=np.uint8)
    t2 = d["t"].copy()
    t2[late] = t2[late] + rng.uniform(0, 0.3, late.sum())
    x1, _, _ = dep_window(np.sort(t2), d["epoch"], d["has"], c2, te)
    inside = np.where((d["t"] >= te - WIN_S) & (d["t"] < te) & d["has"])[0][len(np.where((d["t"] >= te - WIN_S)
                                                                                      & (d["t"] < te))[0]) // 2]
    c3 = d["crops"].copy()
    c3[inside] = 255 - c3[inside]
    x2, _, _ = dep_window(d["t"], d["epoch"], d["has"], c3, te)
    same = x0 is not None and x1 is not None and np.array_equal(x0, x1)
    h0 = hr_from_pred(pp, _forward(net, standardize(x0))) if x0 is not None else np.nan
    h1 = hr_from_pred(pp, _forward(net, standardize(x1))) if x1 is not None else np.nan
    return {"te_s": float(te - d["t"][0]), "future_changed_output_identical": bool(same and h0 == h1),
            "inside_change_changes_input": bool(x2 is not None and not np.array_equal(x0, x2))}


def _dep_ubfc_clip(job: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    cid, video, gt = job
    net, pp = load_model(), post_process()
    bvp = np.asarray([float(v) for v in Path(gt).read_text().split("\n")[0].split()])
    mp = mp_first_target(video)
    row = {"clip_id": cid, "mp_found": mp is not None}
    if mp is None:
        return row
    d_static = read_crops(video, fixed_box=mp_box(mp["bbox"]))
    w0, w0_lab = windows_index(net, pp, d_static["crops"], bvp)
    d = read_tracked(video)
    w1, w1_lab = windows_index(net, pp, d["crops"], bvp)
    dep = ep_dep(net, pp, d, bvp)
    out = row | {"frames": len(d["t"]), "gt_samples": bvp.size, "target_frames_pct": 100 * d["has"].mean(),
                 "W0": w0, "W0_label": w0_lab, "W1": w1, "W1_label": w1_lab, "EP-DEP": dep["hr"],
                 "EP-DEP_label": dep["label"], "windows": dep["windows"], "valid_windows": dep["valid"],
                 "invalid_reasons": json.dumps(dep["reasons"]), "crop_ms_per_frame": d["crop_ms_per_frame"]}
    if cid.endswith("subject10"):
        out["no_future"] = json.dumps(no_future_check(net, pp, d))
    return out


def stage_ubfc_dep(a) -> int:
    from facevitals.evaluation import paired_metrics

    meta = verify_toolbox()
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame(list(ex.map(_dep_ubfc_clip, _ubfc_d2(a))))
    m = {c: paired_metrics(per[c].to_numpy(float), per[f"{c}_label"].to_numpy(float)) for c in ("W0", "W1", "EP-DEP")}
    nf = next((json.loads(v) for v in per.get("no_future", pd.Series(dtype=object)).dropna()), None)
    cov = int(np.isfinite(per["EP-DEP"].to_numpy(float)).sum())
    gate = {"1_no_future_frames": bool(nf and nf["future_changed_output_identical"] and nf["inside_change_changes_input"]),
            "2_mae_le_5": bool(m["EP-DEP"]["mae"] <= 5.0), "2_r_ge_0.80": bool(m["EP-DEP"]["pearson_r"] >= 0.80),
            "2_coverage_all": cov == len(per)}
    for c in ("W0", "W1", "EP-DEP"):
        per[f"err_{c}"] = per[c] - per[f"{c}_label"]
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-ubfc-dep" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    res = {"stage": "D60 step 3 (deployable path, UBFC)", **meta, "clips": len(per), "coverage_ep_dep": cov,
           "gate": gate, "gate_pass": all(gate.values()), "no_future": nf, "metrics_vs_matched_label": m,
           "limit": a.limit}
    (out / "gate.json").write_text(json.dumps(res, indent=2, default=str))
    pd.set_option("display.width", 250)
    cols = ["clip_id", "frames", "target_frames_pct", "windows", "valid_windows", "invalid_reasons", "err_W0",
            "err_W1", "err_EP-DEP", "crop_ms_per_frame"]
    print(per[[c for c in cols if c in per]].round(2).to_string(index=False), file=sys.stderr)
    for c, v in m.items():
        print(f"{c}: MAE {v['mae']:.2f}  r {v['pearson_r']:.3f}  n={v['n']}", file=sys.stderr)
    print(json.dumps({k: res[k] for k in ("gate", "gate_pass", "no_future")}), f"wrote {out}", file=sys.stderr)
    return 0 if res["gate_pass"] else 1


# ---------------------------------------------------------------- stage 3: SRMC frozen comparison
def _srmc_clip(job: tuple) -> dict:
    """D60 SRMC: EP-DEP (primary) and EP-MP offline (static first-target box, whole clip resampled
    to 30 Hz on timestamps; descriptive)."""
    import torch

    torch.set_num_threads(1)
    cid, video, cond = job
    row = {"clip_id": cid, "condition": cond, "error": ""}
    try:
        net, pp = load_model(), post_process()
        d = read_tracked(video, cond)
        dep = ep_dep(net, pp, d)
        dt = np.diff(d["t"])
        row |= {"frames": len(d["t"]), "measured_fps": float(1 / np.median(dt)) if dt.size else np.nan,
                "target_frames_pct": 100 * d["has"].mean() if d["has"].size else 0.0, "EP-DEP|hr": dep["hr"],
                "EP-DEP|windows": dep["windows"], "EP-DEP|valid_windows": dep["valid"],
                "invalid_reasons": json.dumps(dep["reasons"]), "crop_ms_per_frame": d["crop_ms_per_frame"]}
        first = np.where(d["has"])[0]
        if first.size:
            s_ = read_crops(video, cond, fixed_box=d["boxes"][first[0]])  # first target's box, every frame
            row["EP-MP|hr"], _ = ep_rel(net, pp, resample_uniform_30(s_["crops"], s_["t"]).astype(np.float64))
    except Exception as e:  # noqa: BLE001 - report and continue
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def cost(net, pp, n: int = 10) -> dict:
    """Mac single-thread: model forward per 300-frame window (+ post-processing), peak RSS (not Pi)."""
    import torch

    torch.set_num_threads(1)
    x = np.random.default_rng(0).normal(size=(WIN, SIZE, SIZE, 3))
    _forward(net, x)
    t0 = time.perf_counter()
    for _ in range(n):
        _forward(net, x)
    fwd = 1e3 * (time.perf_counter() - t0) / n
    p = _forward(net, x)
    t0 = time.perf_counter()
    for _ in range(n):
        hr_from_pred(pp, p)
    post = 1e3 * (time.perf_counter() - t0) / n
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)  # bytes on macOS
    return {"forward_ms_per_300_frame_window": round(fwd, 1), "postprocess_ms_per_window": round(post, 1),
            "peak_rss_mb_harness_process": round(rss, 1), "threads": 1,
            "params": int(sum(q.numel() for q in net.parameters()))}


def _latest_gate() -> dict:
    gates = sorted(p for p in OUT_ROOT.glob("*-ubfc-dep/gate.json"))
    if not gates:
        raise SystemExit("no stage-2 gate found: run --stage ubfc first")
    return json.loads(gates[-1].read_text()) | {"path": str(gates[-1])}


def evaluate(per: pd.DataFrame, cands: list[str], const: float, n_boot: int, seed: int):
    from facevitals.benchmarks.round1.hr_2sr import _cmp
    from facevitals.benchmarks.round1.hr_sweep import decide
    from facevitals.evaluation import paired_metrics

    rows, comps, dec = [], [], {}
    pairs = [(c, "R0") for c in cands] + [(c, "CHROM-F1") for c in cands] + [("CHROM-F1", "R0")]
    for cond in CONDITIONS:
        d = per[per.condition == cond]
        if d.empty:
            continue
        y = d.ref.to_numpy(float)
        allc = cands + ["CHROM-F1", "R0"]
        common = np.all([np.isfinite(d[f"{c}|hr"].to_numpy(float)) for c in allc], axis=0)
        for c in allc:
            p = d[f"{c}|hr"].to_numpy(float)
            ok = np.isfinite(p)
            own, com = paired_metrics(p[ok], y[ok]), paired_metrics(p[common], y[common])
            rows.append({"condition": cond, "candidate": c, "eligible": len(d), "own_clips": int(ok.sum()),
                         "clip_coverage_pct": 100 * ok.mean(), "own_mae": own["mae"], "own_r": own["pearson_r"],
                         "common_clips": int(common.sum()), "mae": com["mae"], "rmse": com["rmse"],
                         "pearson_r": com["pearson_r"], "within5_pct": com["acc_5bpm_pct"], "bias": com["bias"],
                         "const_mae_common": float(np.mean(np.abs(const - y[common])))})
        for a_, b_ in pairs:
            r = _cmp(d, a_, b_, "hr", "hr", n_boot, seed)
            ok = np.isfinite(d[f"{a_}|hr"].to_numpy(float)) & np.isfinite(d[f"{b_}|hr"].to_numpy(float))
            comps.append({"condition": cond, "comparison": f"{a_} - {b_}",
                          "const_mae_same_clips": float(np.mean(np.abs(const - y[ok]))), **r})
            c = comps[-1]
            drows = [{"method": "hr", "value": b_, "scoring": "common_all", "mae": c["mae_b"], "pearson_r": c["r_b"]},
                     {"method": "hr", "value": a_, "scoring": "common_all", "mae": c["mae_a"], "pearson_r": c["r_a"],
                      "diff_mae_ci_low": c["d_mae_lo"], "diff_mae_ci_high": c["d_mae_hi"],
                      "diff_pearson_r_ci_low": c["d_r_lo"], "diff_pearson_r_ci_high": c["d_r_hi"]}]
            dec[f"{a_} vs {b_} @ {cond}"] = decide(drows, [b_, a_], ["hr"])["hr"]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec


def rule(metrics: pd.DataFrame, comps: pd.DataFrame, dec: dict, cand: str) -> dict:
    """D56 split-level criteria for ``cand`` over R0 ((b) is read across train / val)."""
    cov = metrics.set_index(["condition", "candidate"]).clip_coverage_pct
    c = comps.set_index(["comparison", "condition"])
    worse = [bool(c.loc[(f"{cand} - R0", k), "status"] == "a significantly worse")
             for k in ("c4_vga", "c4_qvga", "c5") if (f"{cand} - R0", k) in c.index]
    out = {"candidate": cand,
           "a_d27_over_R0": dec.get(f"{cand} vs R0 @ baseline", {}).get("chosen") == cand,
           "c_coverage_ok": bool(all(cov.get((k, cand), np.nan) >= cov.get((k, "R0"), np.nan) - 1
                                     for k in ("baseline", "c4_vga"))),
           "d_not_worse_under_constraints": not any(worse)}
    out["all_split_criteria"] = bool(out["a_d27_over_R0"] and out["c_coverage_ok"]
                                     and out["d_not_worse_under_constraints"])
    return out


def stage_srmc(a) -> int:
    from facevitals.benchmarks.round1.constraints import C5_ROOT
    from facevitals.benchmarks.round1.hr_baseline import _clips
    from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS

    t0 = time.time()
    meta = verify_toolbox()
    gate = _latest_gate()
    if not gate["gate_pass"] or gate.get("limit"):
        raise SystemExit(f"D60 UBFC gate not passed ({gate['path']}): stop before SRMC")
    cands = ["EP-DEP", "EP-MP"]
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    clips = _clips(SimpleNamespace(**vars(ns), split=a.split))
    clips = clips[: a.limit] if a.limit else clips
    root = DATA_ROOTS["srmc"]
    saved = pd.read_csv(D55_RUNS[a.split] / "per_clip.csv")
    saved = saved.rename(columns={"R0|chrom": "R0|hr", "CHROM-F1|chrom": "CHROM-F1|hr"})[
        ["clip_id", "group_id", "ref", "condition", "R0|hr", "CHROM-F1|hr"]]
    jobs = []
    for cond in CONDITIONS:
        for c in clips:
            v = C5_ROOT / f"{c['clip_id']}.mp4" if cond == "c5" else root / c["video_path"]
            if not Path(v).is_file():
                raise SystemExit(f"missing input {v}: the C5 encodes must already exist (D40, unchanged)")
            jobs.append((c["clip_id"], str(v), cond))
    print(f"EfficientPhys: {len(jobs)} clip-conditions, candidates {cands}", file=sys.stderr)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        ep = pd.DataFrame(list(ex.map(_srmc_clip, jobs)))
    per = saved.merge(ep, on=["clip_id", "condition"], how="inner")
    missing = len(ep) - len(per)
    net, pp = load_model(), post_process()
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-srmc-{a.split}" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    metrics, comps, dec = evaluate(per, cands, const, a.n_boot, a.seed)
    verdict = rule(metrics, comps, dec, cands[0])
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d56_criteria_on_ep_dep": verdict}, indent=2, default=str))
    errors = ep[ep.error != ""][["clip_id", "condition", "error"]].to_dict("records")
    (out / "run_meta.json").write_text(json.dumps(
        meta | {"experiment": "P2-5c (D60)", "split": a.split, "gate": gate["path"], "candidates": cands,
                "comparators_from": str(D55_RUNS[a.split]), "constant_bpm": const, "conditions": CONDITIONS,
                "unmatched_rows": missing, "errors": errors,
                "no_estimate": ep.assign(nf=~np.isfinite(ep["EP-DEP|hr"].astype(float))).groupby("condition").nf
                .sum().to_dict() if "EP-DEP|hr" in ep else None,
                "baseline_clips_below_25fps": int((ep[ep.condition == "baseline"].measured_fps < 25).sum()),
                "cost_mac": cost(net, pp), "crop_ms_per_frame_median": ep.groupby("condition").crop_ms_per_frame
                .median().round(2).to_dict(), "elapsed_s": round(time.time() - t0, 1), "limit": a.limit,
                "criteria": __doc__}, indent=2, default=str))
    pd.set_option("display.width", 250)
    print(metrics[["condition", "candidate", "own_clips", "clip_coverage_pct", "common_clips", "mae", "pearson_r",
                   "within5_pct", "bias", "const_mae_common"]].round(2).to_string(index=False), file=sys.stderr)
    print(comps[["condition", "comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r",
                 "d_r_lo", "d_r_hi", "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(verdict, indent=1), f"errors: {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P2-5 frozen EfficientPhys-C (D56).")
    p.add_argument("--stage", choices=["ubfc", "geometry", "ubfc-crop", "ubfc-dep", "srmc"], required=True)
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N clips only (not for scoring)")
    a = p.parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"  # inherited by the spawned workers (single-threaded clips, parallel clips)
    return {"ubfc": stage_ubfc, "geometry": stage_geometry, "ubfc-crop": stage_ubfc_crop, "ubfc-dep": stage_ubfc_dep, "srmc": stage_srmc}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
