"""Final HR architecture on public data (D89): R0-CHROM, F1-CHROM, T3-raw, T3-final.

    python -m facevitals.benchmarks.public_compare                  # full run, ~9 min on a 15-core Mac
    python -m facevitals.benchmarks.public_compare --checks <run>   # D90 validity checks, seconds

UBFC (19 local clips, full pipeline; also the existing C5 encodes) and AiPEX ``aipex_v1`` train + val
(75 subjects, forehead / cheek crops, so signal-to-HR stages only). The AiPEX test split is never
opened here. R0 / F1 come from the cached frontend pass (``roi_cache_2sr``), T3 from
``public_t3_worker`` on the original code (T3-final needs it; the chosen T3-raw is ``facevitals.hr_v3``). Get it with
``git worktree add --detach outputs/external/teammate-main a745a78``. Nothing is fitted. Labels: scoring only.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from facevitals.benchmarks.hr_diagnostic import DATA_ROOTS, _ppg_hr, _ubfc_window_ref
from facevitals.contracts import RoiId, RoiObservation
from facevitals.datasets.records import read_manifest
from facevitals.datasets.ubfc import load_ubfc_reference
from facevitals.evaluation import bootstrap_ci, bootstrap_diff_ci, paired_metrics
from facevitals.runtime import SignalStage, apply_overrides, load_config
from facevitals.runtime.pipeline import FrameRecord
from facevitals.runtime.roi_cache import load_records

CACHE = Path("outputs/roi_cache_2sr/835f52edaeb9")
C5_ROOT = Path("datasets/processed/ubfc_c5")
AIPEX_ROOT = Path("datasets/raw/rppg_biases")
AIPEX_SPLIT = Path("datasets/splits/aipex_v1.csv")
T3_REPO = Path("outputs/external/teammate-main")
OUT_ROOT = Path("outputs/benchmarks/public_compare")
METHODS = ("R0", "F1", "T3-raw", "T3-final")
BASE_IDS = ("forehead", "left_cheek", "right_cheek")
LAYOUT = {"R0": BASE_IDS, "F1": ("full_skin",)}


def subset(records: list[FrameRecord], ids: tuple[str, ...]) -> list[FrameRecord]:
    """The same records restricted to the given ROIs (raw values unchanged)."""
    out = []
    for r in records:
        o = r.obs
        if o is not None:
            k = [[x.value for x in o.roi_ids].index(i) for i in ids]
            o = RoiObservation(o.target_id, o.timestamp_s, o.sequence_id, tuple(RoiId(i) for i in ids), o.mean_rgb[k],
                               o.spatial_std_rgb[k], o.valid_pixel_count[k], o.visibility[k], o.valid[k], o.motion_px)
        out.append(FrameRecord(r.timestamp_s, r.sequence_id, r.target_id, r.epoch, r.target_state, o))
    return out


def chrom_updates(records: list[FrameRecord], ids: tuple[str, ...]) -> list[tuple[float, float]]:
    """(output time, HR) of every valid CHROM update of the frozen R0 signal stage on these ROIs."""
    stage = SignalStage.from_config(apply_overrides(load_config(), [f"roi.ids={list(ids)}"]))
    return [(u.output_timestamp_s, u.results["chrom"].value) for u in stage.replay(records)
            if u.results["chrom"].value is not None]


def ubfc_job(job: tuple) -> dict:
    clip, cond = job
    name = clip["clip_id"] + ("" if cond == "baseline" else f"@{cond}")
    records, _ = load_records(CACHE / f"{name}.npz")
    row = {"dataset": "ubfc", "condition": cond, "clip_id": clip["clip_id"], "group_id": clip["group_id"],
           "ref": float(clip["hr_bpm"])}
    tracks = {}
    for m, ids in LAYOUT.items():
        tracks[m] = chrom_updates(subset(records, ids), ids)
        row[m] = float(np.median([h for _, h in tracks[m]])) if tracks[m] else np.nan
    return row | {"_tracks": tracks, "_frame_t": [r.timestamp_s for r in records]}


def crop_stats(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Per-frame mean, std (RGB), unclipped pixel count of a crop (the pipeline's 5 / 250 pixel rule), fps."""
    cap = cv2.VideoCapture(str(path))
    fps, mean, std, count = float(cap.get(cv2.CAP_PROP_FPS)), [], [], []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        px = bgr[..., ::-1].reshape(-1, 3)
        px = px[(px > 5).all(1) & (px < 250).all(1)].astype(float)
        count.append(len(px))
        mean.append(px.mean(0) if len(px) >= 50 else np.full(3, np.nan))
        std.append(px.std(0) if len(px) >= 50 else np.full(3, np.nan))
    cap.release()
    return np.array(mean), np.array(std), np.array(count), fps


def aipex_job(job: tuple) -> dict:
    clip, trace_file = job
    paths = dict(p.split("=") for p in clip["roi_paths"].split(";"))
    usable = [r for r in clip["usable_rois"].split(";") if r]
    st = {r: crop_stats(AIPEX_ROOT / paths[r]) for r in usable}
    n = min(len(s[0]) for s in st.values())
    fps = next(iter(st.values()))[3]
    t = np.arange(n) / fps
    cnt = np.stack([np.where(np.isfinite(st[r][0][:n, 0]), st[r][2][:n], 0) for r in usable], 1).astype(float)
    mu = np.stack([np.nan_to_num(st[r][0][:n]) for r in usable], 1)
    tot = cnt.sum(1)
    pool = np.where(tot[:, None] > 0, (cnt[..., None] * mu).sum(1) / np.maximum(tot, 1)[:, None], np.nan)

    def recs(ids, mean, std, count):
        out = []
        for i in range(n):
            ok = np.isfinite(mean[i, :, 0]) & (count[i] >= 50)
            obs = RoiObservation(1, t[i], i, tuple(RoiId(x) for x in ids), mean[i], std[i], count[i], ok.astype(float),
                                 ok, 0.0)
            out.append(FrameRecord(t[i], i, 1, 0, "locked", obs))
        return out

    row = {"dataset": "aipex", "condition": "baseline", "clip_id": clip["clip_id"], "group_id": clip["group_id"],
           "ref": float(clip["hr_bpm"]), "country": clip["country"], "n_crops": len(usable)}
    r0 = chrom_updates(recs(usable, np.stack([st[r][0][:n] for r in usable], 1),
                            np.stack([st[r][1][:n] for r in usable], 1),
                            np.stack([st[r][2][:n] for r in usable], 1)), tuple(usable))
    f1 = chrom_updates(recs(["full_skin"], pool[:, None], np.zeros((n, 1, 3)), tot[:, None].astype(int)),
                       ("full_skin",))
    row["R0"] = float(np.median([h for _, h in r0])) if r0 else np.nan
    row["F1"] = float(np.median([h for _, h in f1])) if f1 else np.nan
    nan = np.full((n, 3), np.nan)
    np.savez(trace_file, t=t, pool=pool, **{r: (st[r][0][:n] if r in st else nan) for r in BASE_IDS})
    return row


def constant_logo(ref: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Leave-one-group-out median: a constant predictor that never sees the scored group."""
    return np.array([np.median(ref[group != g]) for g in group])


def window_errors(clip: dict, frame_t: np.ndarray, tracks: dict) -> dict:
    """Mean |window HR - PPG HR of the same window| per method (R0/F1: 10 s ending at t; T3: 8 s centred)."""
    ref = _ubfc_window_ref(load_ubfc_reference(DATA_ROOTS["ubfc"], clip), np.asarray(frame_t))
    out = {}
    for m, tr in tracks.items():
        a, b = (4.0, 4.0) if m == "T3" else (10.0, 0.0)
        e = [abs(h - _ppg_hr(*ref, t - a, t + b)) for t, h in tr]
        out[m] = float(np.nanmean(e)) if e else np.nan
    return out


def shuffled_label_test(pred: np.ndarray, ref: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """Is the MAE lower than with labels shuffled between subjects? If not, the estimates carry no
    subject-specific HR information and the MAE only shows where they happen to sit."""
    rng = np.random.default_rng(seed)
    idx = np.array([rng.permutation(len(ref)) for _ in range(n)])
    null = np.abs(pred[None] - ref[idx]).mean(1)
    mae = float(np.abs(pred - ref).mean())
    return {"mae": mae, "shuffled_mae": float(null.mean()), "p": float((1 + (null <= mae + 1e-9).sum()) / (n + 1))}


def checks(run: Path, manifest: Path, n_boot: int, seed: int) -> dict:
    """D90 checks from saved estimates: shuffled labels per dataset; UBFC against the PPG waveform."""
    per = pd.read_csv(run / "per_clip.csv", keep_default_na=True)
    out: dict = {"shuffled_labels": {}, "ubfc_vs_ppg": {}}
    for (ds, cond), d in per.groupby(["dataset", "condition"], sort=False):
        out["shuffled_labels"][f"{ds}/{cond}"] = {
            m: shuffled_label_test(d[m].to_numpy(float), d.ref.to_numpy(float)) for m in METHODS}
    u = per[(per.dataset == "ubfc") & (per.condition == "baseline")]
    clips = {r["clip_id"]: r for r in read_manifest(manifest) if r["dataset"] == "ubfc"}
    ref = []
    for c in u.clip_id:
        t = np.load(CACHE / f"{c}.npz")["t"]
        series = _ubfc_window_ref(load_ubfc_reference(DATA_ROOTS["ubfc"], clips[c]), t)
        ref.append(np.nanmedian([_ppg_hr(*series, s, s + 10) for s in np.arange(t[0], t[-1] - 10, 1.0)]))
    ref, g = np.array(ref), u.group_id.to_numpy()
    out["ubfc_vs_ppg"]["mae"] = {m: float(np.abs(u[m].to_numpy(float) - ref).mean()) for m in METHODS}
    out["ubfc_vs_ppg"]["device_label_vs_ppg"] = float(np.abs(u.ref.to_numpy(float) - ref).mean())
    out["ubfc_vs_ppg"]["d_mae_lo_hi"] = {
        f"{a} - {b}": bootstrap_diff_ci(g, u[a], u[b], ref, "mae", n_boot, seed)
        for a, b in (("T3-raw", "R0"), ("T3-raw", "F1"), ("T3-final", "R0"), ("T3-final", "T3-raw"))}
    out["ubfc_vs_ppg"]["window_mae"] = u.filter(like="win_mae_").mean().to_dict()
    out["t3_confidence_min_median_max"] = {
        f"{ds}/{cond}": [float(d.t3_confidence.min()), float(d.t3_confidence.median()), float(d.t3_confidence.max())]
        for (ds, cond), d in per.groupby(["dataset", "condition"], sort=False)}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="D89 public-data comparison.")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--checks", type=Path, help="only run the D90 checks on a finished run folder")
    a = p.parse_args(argv)
    if a.checks:
        result = checks(a.checks, a.manifest, a.n_boot, a.seed)
        (a.checks / "checks.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0
    rows = [r for r in read_manifest(a.manifest) if r["included"] == "True"]
    ubfc = sorted((r for r in rows if r["dataset"] == "ubfc"), key=lambda r: r["clip_id"])
    with AIPEX_SPLIT.open() as fh:
        split = {r["group_id"]: r["split"] for r in csv.DictReader(x for x in fh if not x.startswith("#"))}
    aipex = [r for r in rows if r["dataset"] == "aipex" and split[r["group_id"]] in ("train", "val")]
    out = (OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    (out / "aipex_traces").mkdir(parents=True)

    uj = [(c, cond) for cond in ("baseline", "c5") for c in ubfc]
    aj = [(c, str(out / "aipex_traces" / f"{c['clip_id']}.npz")) for c in aipex]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(ubfc_job, uj)) + list(ex.map(aipex_job, aj))

    jobs = [{"kind": "video", "clip_id": c["clip_id"], "condition": cond,
             "path": str(((DATA_ROOTS["ubfc"] / c["video_path"]) if cond == "baseline"
                          else C5_ROOT / f"{c['clip_id']}.mp4").resolve())} for c, cond in uj]
    jobs += [{"kind": "traces", "clip_id": c["clip_id"], "condition": "baseline", "path": f} for c, f in aj]
    (out / "t3_jobs.json").write_text(json.dumps(jobs))
    worker = Path(__file__).with_name("public_t3_worker.py").resolve()
    subprocess.run([sys.executable, "-P", str(worker), str(T3_REPO.resolve()), str(out / "t3_jobs.json"),
                    str(out / "t3_results.json"), str(a.workers)], check=True, cwd=out)
    t3 = {(r["clip_id"], r["condition"]): r for r in json.loads((out / "t3_results.json").read_text())}

    by_id = {c["clip_id"]: c for c in ubfc}
    for r in res:
        x = t3[(r["clip_id"], r["condition"])]
        r["T3-raw"], r["T3-final"] = x.get("raw", np.nan), x.get("final", np.nan)
        r["t3_confidence"], r["t3_error"] = x.get("confidence", np.nan), x["error"]
        tracks, ft = r.pop("_tracks", None), r.pop("_frame_t", None)
        if tracks is not None and r["condition"] == "baseline":
            tracks["T3"] = list(zip(x.get("track_t", []), x.get("track_hr", []), strict=True))
            r |= {f"win_mae_{m}": v for m, v in window_errors(by_id[r["clip_id"]], ft, tracks).items()}
    per = pd.DataFrame(res)

    metrics, comps = [], []
    for (ds, cond), d in per.groupby(["dataset", "condition"], sort=False):
        y, g = d.ref.to_numpy(float), d.group_id.to_numpy()
        P = {m: d[m].to_numpy(float) for m in METHODS} | {"constant": constant_logo(y, g)}
        both = np.all([np.isfinite(v) for v in P.values()], axis=0)
        for m, v in P.items():
            s = paired_metrics(v[both], y[both])
            lo, hi = bootstrap_ci(g[both], v[both], y[both], "mae", a.n_boot, a.seed)
            e = v[both] - y[both]
            metrics.append({"dataset": ds, "condition": cond, "method": m, "clips": int(both.sum()),
                            "groups": len(set(g[both])), "coverage_pct": 100 * np.isfinite(v).mean(), "mae": s["mae"],
                            "mae_lo": lo, "mae_hi": hi, "rmse": s["rmse"],
                            "r": np.nan if m == "constant" else s["pearson_r"], "within5_pct": s["acc_5bpm_pct"],
                            "within10_pct": 100 * float(np.mean(np.abs(e) <= 10)), "bias": s["bias"],
                            "loa_lo": e.mean() - 1.96 * e.std(ddof=1), "loa_hi": e.mean() + 1.96 * e.std(ddof=1)})
        pairs = [("F1", "R0"), ("T3-raw", "R0"), ("T3-raw", "F1"), ("T3-final", "R0"), ("T3-final", "F1"),
                 ("T3-final", "T3-raw")] + [(m, "constant") for m in METHODS]
        for x, z in pairs:
            v, lo, hi = bootstrap_diff_ci(g[both], P[x][both], P[z][both], y[both], "mae", a.n_boot, a.seed)
            comps.append({"dataset": ds, "condition": cond, "comparison": f"{x} - {z}", "d_mae": v, "lo": lo, "hi": hi,
                          "status": "better" if hi < 0 else "worse" if lo > 0 else "inconclusive"})
    metrics, comps = pd.DataFrame(metrics), pd.DataFrame(comps)
    per.to_csv(out / "per_clip.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(metrics.round(2).to_string(index=False))
    print(comps.round(2).to_string(index=False))
    print("UBFC per-window MAE (mean over clips):", per.filter(like="win_mae_").mean().round(2).to_dict())
    print("T3 errors:", per.loc[per.t3_error != "", ["dataset", "clip_id", "t3_error"]].to_dict("records"))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
