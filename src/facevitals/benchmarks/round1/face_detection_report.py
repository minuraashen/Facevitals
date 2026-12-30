"""Face detector comparison: visual report from a run directory.

Run::

    python -m facevitals.benchmarks.round1.face_detection_report outputs/benchmarks/face_detection/<run_id>

Writes into the run directory: ``summary.json``, ``tables/*.csv``, ``plots/*.png``,
``sheets/*.jpg`` (frames with every detector's boxes), ``video/*.mp4`` (side-by-side
detectors) and ``index.html``. Sheets and videos show participants' faces: local review only,
never commit, publish or put in slides.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.benchmarks.round1.face_detection_metrics import (
    agreement,
    default_thresholds,
    detection_rates,
    jitter,
    load_run,
    speed,
    threshold_curve,
)

__all__ = ["COLORS", "build_report", "main"]

#: Fixed categorical order (validated palette slots 1-3, all-pairs CVD-safe).
COLORS = {"haar": "#257de0", "yunet": "#f47230", "mediapipe": "#00b894"}
LABELS = {"haar": "Haar cascade", "yunet": "YuNet", "mediapipe": "MediaPipe (BlazeFace)"}
COND_LABELS = {"baseline": "Baseline", "c4_vga": "C4 VGA", "c4_qvga": "C4 QVGA", "c1_low": "C1 low light"}
FACTORS = ("lighting", "skin_tone", "motion", "resolution", "rotated", "part")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def _bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def _style(ax, ylabel: str = "") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------- charts


def _grouped_bars(ax, groups: list[str], dets: list[str], values: dict[tuple[str, str], float],
                  label_values: bool = True) -> None:
    width = 0.8 / len(dets)
    x = np.arange(len(groups))
    for i, d in enumerate(dets):
        ys = [values.get((g, d), math.nan) for g in groups]
        bars = ax.bar(x + (i - (len(dets) - 1) / 2) * width, ys, width * 0.92, color=COLORS[d],
                      label=LABELS[d], edgecolor="white", linewidth=1)
        if label_values:
            for b, y in zip(bars, ys, strict=False):
                if not math.isnan(y):
                    ax.text(b.get_x() + b.get_width() / 2, y + 0.8, f"{y:.0f}", ha="center",
                            va="bottom", fontsize=6.5, color=TEXT2)
    ax.set_xticks(x, groups, fontsize=8, color=TEXT)


def plot_rates_by_condition(rows, dets, out: Path) -> None:
    conds = [c for c in COND_LABELS if any(r["condition"] == c for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in ((axes[0], "detected_pct", "Frames with a face detected (%)"),
                           (axes[1], "multi_pct", "Frames with more than one face (%) - false positives")):
        vals = {(COND_LABELS[r["condition"]], r["detector"]): r[key] for r in rows}
        _grouped_bars(ax, [COND_LABELS[c] for c in conds], dets, vals)
        _style(ax)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    axes[0].set_ylim(0, 108)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_rates_by_factor(rows_by_factor: dict[str, list[dict]], condition: str, dets, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
    for ax, factor in zip(axes.ravel(), FACTORS, strict=False):
        rows = [r for r in rows_by_factor[factor] if r["condition"] == condition]
        levels = sorted({r["level"] for r in rows})
        n = {r["level"]: r["n_frames"] for r in rows}
        vals = {(f"{lv}\n(n={n[lv]})", r["detector"]): r["detected_pct"]
                for r in rows for lv in [r["level"]]}
        _grouped_bars(ax, [f"{lv}\n(n={n[lv]})" for lv in levels], dets, vals)
        _style(ax)
        ax.set_ylim(0, 108)
        ax.set_title(factor.replace("_", " "), fontsize=10, color=TEXT, loc="left")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(f"Detection rate (%) by condition factor - {COND_LABELS[condition]}",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_jitter(jit, dets, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in ((axes[0], "centre", "Box centre shift per frame (% of box width)"),
                           (axes[1], "size", "Box width change per frame (% of box width)")):
        data = [100 * np.asarray(jit.get(d, {}).get(key, [])) for d in dets]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True)
        for patch, d in zip(bp["boxes"], dets, strict=False):
            patch.set(facecolor=COLORS[d], edgecolor=COLORS[d], alpha=0.85)
        for part in ("whiskers", "caps", "medians"):
            for line in bp[part]:
                line.set(color=TEXT2 if part != "medians" else "white", linewidth=1.5)
        for f in bp["fliers"]:
            f.set(marker="o", markersize=4, markerfacecolor=TEXT2, markeredgecolor="white")
        ax.set_xticks(range(1, len(dets) + 1), [LABELS[d] for d in dets], fontsize=8)
        _style(ax)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    fig.text(0.01, 0.01, "One point per clip (median over the 3 s full-frame-rate burst). Lower = steadier.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_speed(sp, dets, out: Path) -> None:
    conds = [c for c in COND_LABELS if any(k[1] == c for k in sp)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = 0.8 / len(dets)
    for i, d in enumerate(dets):
        data = [sp.get((d, c), np.array([])) for c in conds]
        pos = np.arange(len(conds)) + (i - (len(dets) - 1) / 2) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.8, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set(facecolor=COLORS[d], edgecolor=COLORS[d], alpha=0.85)
        for part in ("whiskers", "caps"):
            for line in bp[part]:
                line.set(color=TEXT2)
        for line in bp["medians"]:
            line.set(color="white", linewidth=1.5)
        ax.plot([], [], color=COLORS[d], linewidth=6, label=LABELS[d])
    ax.set_xticks(range(len(conds)), [COND_LABELS[c] for c in conds], fontsize=8)
    _style(ax, "ms per frame")
    ax.set_title("Detection time per frame on this machine (incl. resize to 320 px; warm-up excluded)",
                 fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_threshold_curves(frames, thr, dets, out: Path) -> None:
    fig, axes = plt.subplots(1, len(dets), figsize=(4.2 * len(dets), 3.4))
    for ax, d in zip(np.atleast_1d(axes), dets, strict=False):
        scores = np.array([s for f in frames if f.detector == d and f.condition == "baseline"
                           and f.frame_set == "sparse" for s in f.scores])
        if scores.size == 0:
            continue
        grid = np.linspace(scores.min(), scores.max(), 60)
        det_pct, multi_pct = threshold_curve(frames, d, grid)
        ax.plot(grid, det_pct, color=COLORS[d], linewidth=2, label="face detected")
        ax.plot(grid, multi_pct, color=COLORS[d], linewidth=2, linestyle="--", label=">1 face")
        if math.isfinite(thr[d]):
            ax.axvline(thr[d], color=TEXT2, linewidth=1, linestyle=":")
            ax.text(thr[d], 102, " default", fontsize=7, color=TEXT2, va="bottom")
        _style(ax, "% of frames")
        ax.set_ylim(0, 110)
        ax.set_xlabel("score threshold" if d != "haar" else "cascade level weight", fontsize=8, color=TEXT2)
        ax.set_title(LABELS[d], fontsize=10, color=TEXT, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="center left")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_timeline(frames, thr, dets, clip: str, out: Path) -> None:
    fs = [f for f in frames if f.clip_id == clip and f.condition == "baseline" and f.frame_set == "sparse"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 3.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.6]})
    for i, d in enumerate(dets):
        mine = sorted((f for f in fs if f.detector == d), key=lambda f: f.t_s)
        t = [f.t_s for f in mine]
        n = [len(f.kept(thr[d])) for f in mine]
        ax1.scatter(t, [i] * len(t), c=[COLORS[d] if k == 1 else ("#ffffff" if k == 0 else TEXT) for k in n],
                    edgecolors=COLORS[d], s=18, linewidths=1)
        cx = [(b[0] + b[2] / 2) / f.native_wh[0] * 100 if (b := f.top_box(thr[d])) else np.nan for f in mine]
        ax2.plot(t, cx, color=COLORS[d], linewidth=1.5, label=LABELS[d])
    ax1.set_yticks(range(len(dets)), [LABELS[d] for d in dets], fontsize=7.5)
    ax1.set_ylim(-0.7, len(dets) - 0.3)
    _style(ax1)
    ax1.set_title(f"{clip}: filled = 1 face, hollow = missed, black = >1 face", fontsize=9,
                  color=TEXT, loc="left")
    _style(ax2, "box centre x (% width)")
    ax2.set_xlabel("time (s)", fontsize=8, color=TEXT2)
    ax2.legend(frameon=False, fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- frame sheets


def _draw(img: np.ndarray, per_det: dict, thr: dict, scale: float, dets) -> np.ndarray:
    out = img.copy()
    for d in dets:
        fr = per_det.get(d)
        if fr is None:
            continue
        for i in fr.kept(thr[d]):
            x, y, w, h = (v * scale for v in fr.boxes[i])
            p1, p2 = (round(x), round(y)), (round(x + w), round(y + h))
            cv2.rectangle(out, p1, p2, _bgr(COLORS[d]), 2)
            label = f"{d} {fr.scores[i]:.2f}"
            cv2.putText(out, label, (p1[0] + 2, max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        _bgr(COLORS[d]), 1, cv2.LINE_AA)
    return out


def _tile(path: Path, per_det, thr, dets, caption: str, size: int = 300) -> np.ndarray | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    native_w = next(iter(per_det.values())).native_wh[0]
    img = _draw(img, per_det, thr, img.shape[1] / native_w, dets)
    s = size / max(img.shape[:2])
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    tile = np.full((size + 22, size, 3), 255, np.uint8)
    y0, x0 = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    tile[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    cv2.putText(tile, caption[:48], (4, size + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
    return tile


def _sheet(tiles: list[np.ndarray], cols: int = 5) -> np.ndarray | None:
    if not tiles:
        return None
    h, w = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / cols)
    sheet = np.full((rows * (h + 6), cols * (w + 6), 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * (h + 6):r * (h + 6) + h, c * (w + 6):c * (w + 6) + w] = t
    return sheet


def build_sheets(run_dir: Path, frames, thr, dets) -> dict[str, list[str]]:
    by_frame: dict[tuple, dict] = defaultdict(dict)
    for f in frames:
        if f.frame_set == "sparse":
            by_frame[(f.clip_id, f.condition, f.frame_idx)][f.detector] = f
    out_dir = run_dir / "sheets"
    out_dir.mkdir(exist_ok=True)
    made: dict[str, list[str]] = {"overview": [], "failures": []}
    for cond in COND_LABELS:
        tiles, seen = [], set()
        for (clip, c, idx), per_det in sorted(by_frame.items()):
            if c != cond or clip in seen:
                continue
            p = run_dir / "frames" / clip / f"{c}_{idx}.jpg"
            if p.is_file() and (t := _tile(p, per_det, thr, dets, f"{clip} t={per_det[dets[0]].t_s:.0f}s")) is not None:
                tiles.append(t)
                seen.add(clip)
        if (s := _sheet(tiles)) is not None:
            name = f"overview_{cond}.jpg"
            cv2.imwrite(str(out_dir / name), s, [cv2.IMWRITE_JPEG_QUALITY, 85])
            made["overview"].append(name)
    for d in dets:
        tiles = []
        for (clip, c, idx), per_det in sorted(by_frame.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
            if d not in per_det:
                continue
            n = len(per_det[d].kept(thr[d]))
            p = run_dir / "frames" / clip / f"{c}_{idx}.jpg"
            if n != 1 and p.is_file():
                what = "missed" if n == 0 else f"{n} faces"
                t = _tile(p, per_det, thr, dets, f"{what} | {COND_LABELS[c]} | {clip} t={per_det[d].t_s:.0f}s")
                if t is not None:
                    tiles.append(t)
            if len(tiles) >= 40:
                break
        if (s := _sheet(tiles)) is not None:
            name = f"failures_{d}.jpg"
            cv2.imwrite(str(out_dir / name), s, [cv2.IMWRITE_JPEG_QUALITY, 85])
            made["failures"].append(name)
    return made


# ---------------------------------------------------------------- side-by-side video


def _pick_video_clips(clips: dict[str, dict[str, str]], n: int = 3) -> list[str]:
    wanted = [lambda c: c["lighting"] == "Dim", lambda c: c["motion"] == "task",
              lambda c: c["skin_tone"] == "Dark", lambda c: c["rotated"] == "rotated"]
    chosen: list[str] = []
    for rule in wanted:
        for cid, c in sorted(clips.items()):
            if rule(c) and cid not in chosen:
                chosen.append(cid)
                break
        if len(chosen) >= n:
            break
    return chosen


def build_videos(run_dir: Path, meta: dict, clips, dets, seconds: float = 8.0) -> list[str]:
    from facevitals.vision.detectors import create_detector

    ffmpeg = shutil.which("ffmpeg")
    data_root = Path(meta.get("data_root", "datasets/raw/FaceVitals"))
    detectors = {d: create_detector(d, meta["config"]["max_side"]) for d in dets}
    thr = default_thresholds(meta)
    out_dir = run_dir / "video"
    out_dir.mkdir(exist_ok=True)
    made = []
    for clip in _pick_video_clips(clips):
        src_path = data_root / clips[clip]["video_path"]
        panel_h = 360
        writer, proc, out = None, None, out_dir / f"side_by_side_{clip}.mp4"
        with VideoFileSource(src_path, start_s=5.0, end_s=5.0 + seconds) as src:
            fps = src.info.nominal_fps or 30.0
            for f in src:
                s = panel_h / f.height
                pw = round(f.width * s) // 2 * 2
                panels = []
                for d, det in detectors.items():
                    found = [x for x in det.detect(f.rgb) if x.score >= thr[d]]
                    img = cv2.resize(f.rgb, (pw, panel_h), interpolation=cv2.INTER_AREA)
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    for x in found:
                        bx, by, bw, bh = (v * s for v in x.bbox_xywh)
                        cv2.rectangle(img, (round(bx), round(by)), (round(bx + bw), round(by + bh)),
                                      _bgr(COLORS[d]), 2)
                    cv2.rectangle(img, (0, 0), (pw, 22), (255, 255, 255), -1)
                    cv2.putText(img, f"{LABELS[d]}: {len(found)} face(s)", (6, 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, _bgr(COLORS[d]), 1, cv2.LINE_AA)
                    panels.append(img)
                frame = np.hstack(panels)
                if proc is None and writer is None:
                    h, w = frame.shape[:2]
                    if ffmpeg:
                        proc = subprocess.Popen(
                            [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "23", str(out)], stdin=subprocess.PIPE)
                    else:
                        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if proc is not None:
                    proc.stdin.write(frame.tobytes())
                else:
                    writer.write(frame)
        if proc is not None:
            proc.stdin.close()
            proc.wait()
        if writer is not None:
            writer.release()
        if out.is_file():
            made.append(out.name)
    for det in detectors.values():
        det.close()
    return made


# ---------------------------------------------------------------- html


def _table(rows: list[dict], cols: list[str] | None = None) -> str:
    if not rows:
        return "<p>No data.</p>"
    cols = cols or list(rows[0])
    head = "".join(f"<th>{html.escape(c.replace('_', ' '))}</th>" for c in cols)
    body = ""
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = "-" if math.isnan(v) else f"{v:.1f}"
            name = LABELS.get(v, COND_LABELS.get(v, v)) if isinstance(v, str) else v
            cells.append(f"<td>{html.escape(str(name))}</td>")
        body += "<tr>" + "".join(cells) + "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_report(run_dir: Path, videos: bool = True) -> Path:
    meta, clips, frames = load_run(run_dir)
    thr = default_thresholds(meta)
    dets = [d for d in COLORS if d in meta["detectors"]]
    (run_dir / "plots").mkdir(exist_ok=True)
    (run_dir / "plots" / "timelines").mkdir(exist_ok=True)

    overall = detection_rates(frames, thr, clips)
    by_factor = {f: detection_rates(frames, thr, clips, factor=f) for f in FACTORS}
    jit = jitter(frames, thr)
    agree = agreement(frames, thr)
    sp = speed(frames)
    speed_rows = [{"detector": d, "condition": c, "n_calls": int(v.size),
                   "median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))}
                  for (d, c), v in sorted(sp.items()) if v.size]
    jitter_rows = [{"detector": d, "n_clips": len(jit[d]["centre"]),
                    "median_centre_shift_pct": 100 * float(np.median(jit[d]["centre"])),
                    "median_size_change_pct": 100 * float(np.median(jit[d]["size"]))}
                   for d in dets if d in jit and jit[d]["centre"]]

    _write_csv(run_dir / "tables" / "detection_by_condition.csv", overall)
    for f, rows in by_factor.items():
        _write_csv(run_dir / "tables" / f"detection_by_{f}.csv", rows)
    _write_csv(run_dir / "tables" / "speed.csv", speed_rows)
    _write_csv(run_dir / "tables" / "jitter.csv", jitter_rows)
    _write_csv(run_dir / "tables" / "agreement.csv", agree)
    summary = {"run_id": meta["run_id"], "thresholds": {d: thr[d] for d in dets},
               "n_clips": len(clips), "detection_by_condition": overall, "speed": speed_rows,
               "jitter": jitter_rows, "agreement": agree}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    plot_rates_by_condition(overall, dets, run_dir / "plots" / "detection_by_condition.png")
    for cond in ("baseline", "c1_low", "c4_qvga"):
        if any(r["condition"] == cond for r in overall):
            plot_rates_by_factor(by_factor, cond, dets, run_dir / "plots" / f"detection_by_factor_{cond}.png")
    plot_jitter(jit, dets, run_dir / "plots" / "jitter.png")
    plot_speed(sp, dets, run_dir / "plots" / "speed.png")
    plot_threshold_curves(frames, thr, dets, run_dir / "plots" / "threshold_curves.png")
    for clip in clips:
        plot_timeline(frames, thr, dets, clip, run_dir / "plots" / "timelines" / f"{clip}.png")
    sheets = build_sheets(run_dir, frames, thr, dets)
    vids = build_videos(run_dir, meta, clips, dets) if videos else []

    cfg = meta["config"]
    sw = meta["software"]
    n_sparse = len({(f.clip_id, f.frame_idx) for f in frames if f.frame_set == "sparse"})
    legend = " ".join(f'<span class="key" style="--c:{COLORS[d]}"></span>{LABELS[d]}' for d in dets)
    img = lambda p, alt: f'<img src="{p}" alt="{html.escape(alt)}" loading="lazy">'
    parts = [
        f"<h1>Face detector comparison <small>{meta['run_id']}</small></h1>",
        ('<p class="warn">Contains frames of study participants. Local review only: do not commit, '
         "share, publish or put in slides.</p>"),
        f"<p>{legend}</p>",
        (f"<p class='meta'>{len(clips)} clips from SRMC {cfg['split']} split "
         f"({meta['data']['split_version']}), {n_sparse} sparse frames at {cfg['fps']} fps "
         f"(first {cfg['max_duration_s']:.0f} s) x {len(cfg['conditions'])} conditions, plus a "
         f"{cfg['burst_s']:.0f} s full-rate burst per clip. Detector input long side {cfg['max_side']} px. "
         f"Default thresholds: YuNet 0.9, MediaPipe 0.5, Haar: all cascade detections (minNeighbors 3). "
         f"Machine: {html.escape(sw['platform'])}; Python {sw['python']}, OpenCV {sw['opencv']}. "
         "Speeds are for this machine, not the Raspberry Pi.</p>"),
        "<h2>1. Detection by condition</h2>", img("plots/detection_by_condition.png", "detection by condition"),
        _table(overall, ["detector", "condition", "n_frames", "detected_pct", "multi_pct",
                         "missed_while_others_agree_pct"]),
        ("<p class='note'>missed while others agree = this detector found nothing although both other "
         "detectors found overlapping boxes (a miss on a clearly visible face).</p>"),
        "<h2>2. Where each detector fails (by factor)</h2>",
    ]
    for cond in ("baseline", "c1_low", "c4_qvga"):
        if (run_dir / "plots" / f"detection_by_factor_{cond}.png").is_file():
            parts.append(img(f"plots/detection_by_factor_{cond}.png", f"factors {cond}"))
    parts += [
        "<h2>3. Box stability (jitter)</h2>", img("plots/jitter.png", "jitter"), _table(jitter_rows),
        "<h2>4. Agreement between detectors (baseline)</h2>", _table(agree),
        "<h2>5. Speed</h2>", img("plots/speed.png", "speed"), _table(speed_rows),
        "<h2>6. Threshold curves (baseline)</h2>", img("plots/threshold_curves.png", "threshold curves"),
        "<h2>7. Frames: one per clip and condition</h2>",
    ]
    for s in sheets["overview"]:
        parts += [f"<h3>{COND_LABELS[s[9:-4]]}</h3>", img(f"sheets/{s}", s)]
    parts.append("<h2>8. Failure frames per detector (missed or more than one face)</h2>")
    for s in sheets["failures"]:
        parts += [f"<h3>{LABELS[s[9:-4]]}</h3>", img(f"sheets/{s}", s)]
    if vids:
        parts.append("<h2>9. Side-by-side videos (every frame, 8 s)</h2>")
        parts += [f"<h3>{v[13:-4]}</h3><video src='video/{v}' controls muted loop></video>" for v in vids]
    parts.append("<h2>10. Per-clip timelines (baseline)</h2>")
    parts += [img(f"plots/timelines/{c}.png", c) for c in clips]

    css = ("body{font:14px/1.45 -apple-system,system-ui,sans-serif;color:#191919;max-width:1320px;"
           "margin:24px auto;padding:0 16px}h1 small{color:#666;font-weight:400;font-size:.6em}"
           "img,video{max-width:100%;border:1px solid #eee;margin:6px 0}table{border-collapse:collapse;"
           "margin:8px 0 18px;font-size:12.5px}th,td{border-bottom:1px solid #eee;padding:3px 10px;"
           "text-align:right}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}"
           ".warn{background:#fff3e0;border-left:4px solid #f47230;padding:8px 12px}.meta,.note{color:#666}"
           ".key{display:inline-block;width:12px;height:12px;background:var(--c);margin:0 4px 0 14px;"
           "border-radius:2px;vertical-align:-1px}")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>Face detector comparison "
            f"{meta['run_id']}</title><style>{css}</style></head><body>{''.join(parts)}</body></html>")
    out = run_dir / "index.html"
    out.write_text(page)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the face detector comparison report.")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args(argv)
    out = build_report(a.run_dir, videos=not a.no_video)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
