"""P3-3 (D67): F1 mask-stability measurement (diagnostic only; F1-CHROM unchanged).

    python -m facevitals.benchmarks.round1.mask_stability

Real clips (D41 set, original + C5): per frame, the similarity transform between consecutive
landmark sets, mask turnover after alignment (whole F1, outer boundary, cut-outs, clipping), and the
same-image counterfactual: the change of the F1 mean caused by support alone. Its cumulative sum s is
removed from the F1 trace x; CHROM(x) vs CHROM(x - s) gives rho (in-band power of the difference
relative to CHROM(x)). Synthetic textured face with known pulse, landmark jitter and motion as
controls. Rules: D67 (fixed). Reference signals are used for diagnostics only.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from facevitals.rppg.classical.chrom import chrom
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import HR_BAND_HZ, bandpass
from facevitals.signal.resample import resample_uniform
from facevitals.signal.spectrum import dominant_frequency

R0_CFG = Path("configs/deployment/round1_classical.yaml")
SRMC = ["S_AB10_Resting", "S_AB49_Resting", "S_AB56_Resting", "S_AB74_Resting", "S_AB81_Resting",
        "S_N52_Med_Task1", "S_N74_Resting", "S_N77_Dim_Task1"]
UBFC = ["D2_subject1", "D2_subject10", "D2_subject11", "D2_subject12", "D2_subject13", "D2_subject14"]
C5_DIAG = Path("datasets/processed/c5_diag/c5")
OUT_ROOT = Path("outputs/diagnostics/mask_stability")
DARK, BRIGHT = 5, 250
DC = np.array([180.0, 120.0, 100.0])
BLOOD = np.array([0.33, 0.77, 0.53]) / 0.77


# ---------------------------------------------------------------- geometry
def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares similarity (Umeyama) src -> dst; returns (2 x 3 matrix, RMS residual px)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sig, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, d]) @ vt
    scale = (sig * [1.0, d]).sum() / (a ** 2).sum(1).mean()
    m = np.hstack([scale * r, (md - scale * r @ ms)[:, None]])
    res = np.sqrt(np.mean(np.sum((src @ m[:, :2].T + m[:, 2] - dst) ** 2, 1)))
    return m, float(res)


def masks(points: np.ndarray, hw: tuple[int, int]) -> dict | None:
    """Full-frame bool masks: F1 (``full_skin_mask``), its outer part (eroded oval) and cut-outs."""
    import cv2

    from facevitals.roi.extract import _rasterise
    from facevitals.roi.full_skin import (
        ERODE_FRACTION,
        FACE_OVAL,
        LEFT_EYE_BROW,
        LIPS,
        RIGHT_EYE_BROW,
        full_skin_mask,
    )

    m = full_skin_mask(points, hw)
    if m is None:
        return None
    f1, x0, y0 = m
    oval = points[list(FACE_OVAL)]
    bh, bw = f1.shape
    outer = _rasterise(oval, x0, y0, bw, bh) > 0
    cut = np.zeros_like(outer)
    for ring in (RIGHT_EYE_BROW, LEFT_EYE_BROW, LIPS):
        hull = cv2.convexHull(points[list(ring)].astype(np.float32)).reshape(-1, 2).astype(float)
        cut |= _rasterise(hull, x0, y0, bw, bh) > 0
    rad = round(min(bw, bh) * ERODE_FRACTION)
    if rad >= 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1,) * 2)
        outer = cv2.erode(outer.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

    def full(a):
        z = np.zeros(hw, bool)
        fx0, fy0 = max(x0, 0), max(y0, 0)
        fx1, fy1 = min(x0 + bw, hw[1]), min(y0 + bh, hw[0])
        if fx0 < fx1 and fy0 < fy1:
            z[fy0:fy1, fx0:fx1] = a[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
        return z

    return {"f1": full(f1), "outer": full(outer), "cut": full(cut & (_rasterise(oval, x0, y0, bw, bh) > 0))}


def _warp(mask: np.ndarray, m: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.warpAffine(mask.astype(np.uint8), m, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST) > 0


def _mean(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    v = img[m]
    return v.mean(0) if v.size else np.full(3, np.nan)


def frame_step(img, pts, prev) -> tuple[dict, dict]:
    """Per-frame measurements against the previous frame state; returns (row, state)."""
    hw = img.shape[:2]
    mk = masks(pts, hw)
    if mk is None:
        return {"ok": False}, None
    unclip = (img.min(2) > DARK) & (img.max(2) < BRIGHT)
    cur = mk["f1"] & unclip
    row = {"ok": True, "area": int(mk["f1"].sum()), "clipped_frac": float(1 - cur.sum() / max(1, mk["f1"].sum())),
           "x": _mean(img, cur)}
    face_w = float(np.ptp(pts[:, 0]))
    if prev is not None:
        a, res = similarity(prev["pts"], pts)
        row |= {"align_rms_px": res, "align_rms_pct_face": 100 * res / face_w}
        for name in ("f1", "outer", "cut"):
            w = _warp(prev[name], a)
            n = max(1, int(mk[name].sum()))
            row[f"{name}_enter"] = float((mk[name] & ~w).sum() / n)
            row[f"{name}_leave"] = float((w & ~mk[name]).sum() / n)
            if name == "f1":
                row["delta"] = row["x"] - _mean(img, w & unclip)
                row["iou_camera"] = float((mk["f1"] & prev["f1"]).sum() / max(1, (mk["f1"] | prev["f1"]).sum()))
        row["clipped_change"] = row["clipped_frac"] - prev["clipped_frac"]
    return row, {"pts": pts, "clipped_frac": row["clipped_frac"], **mk}


# ---------------------------------------------------------------- signal path
def wave(rgb: np.ndarray, fs: float) -> np.ndarray:
    return bandpass(detrend_signal(chrom(rgb, fs), fs, "smoothness_priors", 0.5), fs, HR_BAND_HZ, order=2)


def ref_wave(ppg: np.ndarray, fs: float) -> np.ndarray:
    return bandpass(detrend_signal(ppg, fs, "smoothness_priors", 0.5), fs, HR_BAND_HZ, order=2)


def windows(t, x, s, ok, ppg=None, true_bpm=None) -> list[dict]:
    """10 s windows every 1 s on the uniform grid; windows containing a break are skipped."""
    g, xu, fs = resample_uniform(t, np.column_stack([x, x - s, ok.astype(float)] + ([ppg] if ppg is not None else [])))
    n, rows = round(10 * fs), []
    for i0 in range(0, len(g) - n + 1, round(fs)):
        w = xu[i0:i0 + n]
        if w[:, 6].min() < 1.0:
            continue
        a, b = wave(w[:, 0:3], fs), wave(w[:, 3:6], fs)
        va = float(np.var(a))
        hra, hrb = 60 * dominant_frequency(a, fs), 60 * dominant_frequency(b, fs)
        r = {"rho": float(np.var(a - b) / va) if va > 0 else np.nan, "hr_x": hra, "hr_stable": hrb,
             "hr_change": abs(hra - hrb)}
        if ppg is not None:
            r["hr_ref"] = 60 * dominant_frequency(ref_wave(w[:, 7], fs), fs)
        if true_bpm is not None:
            r["hr_ref"] = true_bpm
            f = np.fft.rfftfreq(8192, 1 / fs)
            p = np.abs(np.fft.rfft(a, 8192)) ** 2
            band = (f >= HR_BAND_HZ[0]) & (f <= HR_BAND_HZ[1])
            on = band & (np.abs(f - true_bpm / 60) <= 0.1)
            r["snr_db"] = float(10 * np.log10(p[on].sum() / max(p[band & ~on].sum(), 1e-30)))
        rows.append(r)
    return rows


def _trace(rows: list[dict], t: list[float]):
    ok = np.array([r["ok"] and "delta" in r and np.all(np.isfinite(r["delta"])) for r in rows])
    x = np.array([r["x"] if r["ok"] else np.full(3, np.nan) for r in rows])
    d = np.array([r["delta"] if ok[i] else np.zeros(3) for i, r in enumerate(rows)])
    good = np.all(np.isfinite(x), 1)
    x[~good] = np.nanmean(x, 0)
    return np.asarray(t), x, np.cumsum(d, 0), ok & good


# ---------------------------------------------------------------- real clips
def real_clip(job: tuple) -> dict:
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.runtime import FrontendStage, load_config

    cid, ds, cond, video, ref_path = job
    cv2.setNumThreads(1)
    stage = FrontendStage.from_config(load_config(R0_CFG))
    rows, ts, prev, last_id = [], [], None, None
    try:
        with VideoFileSource(video) as src:
            for f in src:
                r, _ = stage.process(f)
                ts.append(f.timestamp_s)
                if r.target_id != last_id:  # never compare masks across identities
                    prev, last_id = None, r.target_id
                if r.target is None or r.landmarks is None or r.landmarks.scheme != "mediapipe_478":
                    rows.append({"ok": False})
                    prev = None
                    continue
                row, prev = frame_step(np.asarray(f.rgb), np.asarray(r.landmarks.points, float), prev)
                rows.append(row)
    finally:
        stage.close()
    t, x, s, ok = _trace(rows, ts)
    ppg = None
    if ref_path:
        from facevitals.datasets.ubfc import read_dataset2_gt

        rs = read_dataset2_gt(ref_path)
        if cond == "orig" and rs.per_frame and len(rs.ppg) >= len(t):
            ppg = np.asarray(rs.ppg[: len(t)], float)
    w = windows(t, x, s, ok, ppg)
    fr = pd.DataFrame([r for r in rows if r.get("ok") and "delta" in r])
    num = [c for c in fr.columns if c not in ("ok", "x", "delta")]
    return {"clip_id": cid, "dataset": ds, "condition": cond, "frames": len(rows), "frames_measured": len(fr),
            "frame_stats": {c: [float(fr[c].median()), float(fr[c].quantile(0.95))] for c in num} if len(fr) else {},
            "windows": w}


# ---------------------------------------------------------------- synthetic controls
def _template() -> np.ndarray:
    """Landmark geometry (no image kept) from the first UBFC D2 subject-10 frame with landmarks."""
    from facevitals.acquisition import VideoFileSource
    from facevitals.runtime import FrontendStage, load_config

    stage = FrontendStage.from_config(load_config(R0_CFG))
    try:
        with VideoFileSource("datasets/raw/UBFC/DATASET_2/subject10/vid.avi") as src:
            for f in src:
                r, _ = stage.process(f)
                if r.landmarks is not None:
                    return np.asarray(r.landmarks.points, float)
    finally:
        stage.close()
    raise RuntimeError("no landmarks for the template")


def synth_case(job: tuple) -> dict:
    import cv2

    name, tpl, sigma, motion, pulse, seed = job
    rng = np.random.default_rng(seed)
    h, w, fs, n = 480, 640, 30.0, 1800
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 6)
    tex = 1 + 0.2 * tex / np.abs(tex).max()
    mk = masks(tpl, (h, w))
    skin = (_mask_oval(tpl, (h, w)) & ~mk["cut"]).astype(float)
    base = np.where(skin[..., None] > 0, DC, np.array([60.0, 80.0, 90.0])) * tex[..., None]
    base[mk["cut"]] *= 0.5
    rows, ts, prev = [], [], None
    for i in range(n):
        t = i / fs
        ang = np.deg2rad(2.0 * np.sin(2 * np.pi * 0.15 * t)) if motion else 0.0
        dx = 6.0 * np.sin(2 * np.pi * 0.25 * t) if motion else 0.0
        c = tpl.mean(0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        m = np.hstack([rot, (c - rot @ c + [dx, 0])[:, None]])
        p = 1e-3 * np.sin(2 * np.pi * 72.4 / 60 * t + 0.7) if pulse else 0.0
        img = base * (1 + p * BLOOD * skin[..., None])
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        pts = tpl @ m[:, :2].T + m[:, 2] + rng.normal(0, sigma, tpl.shape)
        row, prev = frame_step(img, pts, prev)
        rows.append(row)
        ts.append(t)
    t, x, s, ok = _trace(rows, ts)
    wr = windows(t, x, s, ok, true_bpm=72.4 if pulse else None)
    fr = pd.DataFrame([r for r in rows if r.get("ok") and "delta" in r])
    return {"case": name, "sigma_px": sigma, "motion": motion, "pulse": pulse, "windows": wr,
            "f1_enter_median": float(fr.f1_enter.median()), "align_rms_median": float(fr.align_rms_px.median())}


def _mask_oval(pts, hw):
    from facevitals.roi.extract import _rasterise
    from facevitals.roi.full_skin import FACE_OVAL

    z = np.zeros(hw, bool)
    z[:, :] = _rasterise(pts[list(FACE_OVAL)], 0, 0, hw[1], hw[0]) > 0
    return z


# ---------------------------------------------------------------- run
def main() -> int:
    from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS

    man = pd.read_csv("datasets/manifests/manifest.csv").set_index("clip_id")
    jobs = []
    for ds, ids in (("srmc", SRMC), ("ubfc", UBFC)):
        for cid in ids:
            root = DATA_ROOTS[ds]
            ref = str(root / man.loc[cid, "reference_path"]) if ds == "ubfc" else None
            jobs.append((cid, ds, "orig", str(root / man.loc[cid, "video_path"]), ref))
            jobs.append((cid, ds, "c5", str(C5_DIAG / ds / f"{cid}.mp4"), ref))
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as ex:
        real = list(ex.map(real_clip, jobs))
    sig_real = float(np.median([c["frame_stats"]["align_rms_px"][0] for c in real
                                if c["dataset"] == "srmc" and c["condition"] == "orig" and c["frame_stats"]]))
    tpl = _template()
    cases = [("stationary", 0.0, False, True), ("jitter_0.5x", 0.5 * sig_real, False, True),
             ("jitter_1x", sig_real, False, True), ("jitter_2x", 2 * sig_real, False, True),
             ("motion_jitter_1x", sig_real, True, True), ("nopulse_stationary", 0.0, False, False),
             ("nopulse_motion_jitter_1x", sig_real, True, False)]
    with ProcessPoolExecutor(7, mp_context=get_context("spawn")) as ex:
        syn = list(ex.map(synth_case, [(c, tpl, s, m, p, 7) for c, s, m, p in cases]))
    out = OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "real.json").write_text(json.dumps(real, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "synthetic.json").write_text(json.dumps(syn, default=float))
    # summaries
    rs = []
    for c in real:
        w = pd.DataFrame(c["windows"])
        r = {"clip_id": c["clip_id"], "dataset": c["dataset"], "condition": c["condition"], "frames": c["frames"],
             "measured": c["frames_measured"], "windows": len(w)}
        for k in ("area", "f1_enter", "f1_leave", "outer_enter", "cut_enter", "clipped_frac", "align_rms_px",
                  "align_rms_pct_face", "iou_camera"):
            if k in c["frame_stats"]:
                r[k] = c["frame_stats"][k][0]
        if len(w):
            r |= {"rho_median": float(w.rho.median()), "hr_change_median": float(w.hr_change.median()),
                  "hr_change_gt3_pct": float(100 * np.mean(w.hr_change > 3))}
            if "hr_ref" in w:
                r |= {"err_x_median": float((w.hr_x - w.hr_ref).abs().median()),
                      "err_stable_median": float((w.hr_stable - w.hr_ref).abs().median())}
        rs.append(r)
    rs = pd.DataFrame(rs)
    ss = []
    for c in syn:
        w = pd.DataFrame(c["windows"])
        r = {"case": c["case"], "sigma_px": c["sigma_px"], "windows": len(w), "f1_enter_median": c["f1_enter_median"],
             "align_rms_median": c["align_rms_median"], "rho_median": float(w.rho.median()),
             "hr_x_median": float(w.hr_x.median())}
        if c["pulse"]:
            r |= {"err_gt3_pct": float(100 * np.mean((w.hr_x - 72.4).abs() > 3)), "snr_db_median": float(w.snr_db.median()),
                  "err_gt3_pct_stable": float(100 * np.mean((w.hr_stable - 72.4).abs() > 3))}
        ss.append(r)
    ss = pd.DataFrame(ss).set_index("case")
    so = rs[(rs.dataset == "srmc") & (rs.condition == "orig")]
    uo = rs[(rs.dataset == "ubfc") & (rs.condition == "orig")]
    ctrl, mj = ss.loc["stationary"], ss.loc["motion_jitter_1x"]
    dec = {"sigma_real_px": sig_real,
           "R1_clips_rho_ge_0.10": int((so.rho_median >= 0.10).sum()), "R1": bool((so.rho_median >= 0.10).sum() >= 5),
           "R2_err_gt3_increase_pp": float(mj.err_gt3_pct - ctrl.err_gt3_pct),
           "R2_snr_drop_db": float(ctrl.snr_db_median - mj.snr_db_median),
           "R2": bool(mj.err_gt3_pct - ctrl.err_gt3_pct >= 10 or ctrl.snr_db_median - mj.snr_db_median >= 3),
           "R3_ubfc_median_err_change": float((uo.err_stable_median - uo.err_x_median).median()),
           "R3": bool((uo.err_stable_median - uo.err_x_median).median() <= 0.5)}
    dec["proceed_to_stabilization"] = bool(dec["R1"] and dec["R2"] and dec["R3"])
    rs.to_csv(out / "real_summary.csv", index=False)
    ss.to_csv(out / "synthetic_summary.csv")
    (out / "decision.json").write_text(json.dumps(dec, indent=2))
    pd.set_option("display.width", 250)
    cols = ["clip_id", "condition", "measured", "windows", "f1_enter", "f1_leave", "outer_enter", "cut_enter",
            "clipped_frac", "align_rms_px", "align_rms_pct_face", "iou_camera", "rho_median", "hr_change_median",
            "hr_change_gt3_pct", "err_x_median", "err_stable_median"]
    print(rs[[c for c in cols if c in rs]].round(4).to_string(index=False), file=sys.stderr)
    print(ss.round(3).to_string(), file=sys.stderr)
    print(json.dumps(dec, indent=1), f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
