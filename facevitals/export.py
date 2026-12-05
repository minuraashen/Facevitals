"""Submission files (docs/04): RoundX_Condition_Constraint.mat per condition, and one folder per subject
recording with target_video.mp4, reference_signal.csv and processed_output.csv.

Naming:
- .mat: Round1_Baseline_None, Round1_LowLight_C1, Round1_LowResolution_C4, Round1_LowBandwidth_C5.
  Stress variants (QVGA, C1 auto-exposure, C5 with B-frames) and the C5 on-device mode are stored inside
  the matching .mat as `stress_tests` (summary per variant).
- subject folders: Subject{ID}_{SkinTone}_{Condition}_{Task} built from Dataset/subjects_manifest.csv
  (rule-book pattern; the 4th field is the task because one subject has several recordings per condition).
- facial_video: by default a reference to target_video.mp4 plus its properties, not the raw frames
  (a 30 s 1080p clip is ~5 GB of raw frames; open question docs/10 #1). --mat-frames crop stores face crops.
"""
from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path

import numpy as np
import scipy.io

from .constraints import ffmpeg_exe, parse_condition
from .metrics import summary

MAT_NAME = {"base": "Round1_Baseline_None", "c1_50": "Round1_LowLight_C1",
            "c4_640x480": "Round1_LowResolution_C4", "c5": "Round1_LowBandwidth_C5"}
STRESS_OF = {"c4_320x240": "c4_640x480", "c1_50_auto": "c1_50", "c5_bf": "c5", "c5_ondevice": "c5"}
COND_LABEL = {"base": "Baseline_None", "c1_50": "LowLight_C1", "c4_640x480": "LowResolution_C4",
              "c5": "LowBandwidth_C5", "c4_320x240": "LowResolution_C4_QVGA_stress",
              "c1_50_auto": "LowLight_C1_autoexposure_stress", "c5_bf": "LowBandwidth_C5_bframes_stress",
              "c5_ondevice": "LowBandwidth_C5_ondevice"}
CONSTRAINT_DESC = {
    "base": "None (unconstrained baseline, original recording)",
    "c1_50": "C1 low light: 50 lux, fixed exposure (linear-light sensor model, shot+read noise; reference 2000 lux = organizer Bright)",
    "c1_50_auto": "C1 low light: 50 lux, ISO-capped auto exposure (x8; reference 2000 lux = organizer Bright)",
    "c4_640x480": "C4 low resolution: fit inside 640x480, antialiased bicubic",
    "c4_320x240": "C4 low resolution stress: fit inside 320x240, antialiased bicubic",
    "c5": "C5 low bandwidth: H.264 500 kbps, 10 fps, <=640 px, no B-frames, sender averages the frames of each 1/10 s",
    "c5_ondevice": "C5 on-device mode: phone sends 10 Hz ROI colour traces (~13 kbps) instead of video",
    "c5_bf": "C5 low bandwidth stress: H.264 500 kbps, 10 fps, <=640 px, default B-frames",
}


def subject_folder(row) -> str:
    """Subject{ID}_{SkinTone}_{Condition}_{Task}, e.g. SubjectN045_Fair_LowLight_Task2."""
    task = row.task if isinstance(row.task, str) and row.task else "Clip"
    skin = row.skin_tone if isinstance(row.skin_tone, str) and row.skin_tone else "Unknown"
    return f"Subject{row.subject_id}_{skin}_{row.condition}_{task}"


def mat_key(name: str) -> str:
    """MATLAB struct field names: letters, digits, underscore; must start with a letter."""
    k = "".join(ch if ch.isalnum() else "_" for ch in name)
    return k if k[:1].isalpha() else "S_" + k


def remux_to_mp4(src: str, dst: str) -> None:
    """Raw video into target_video.mp4 WITHOUT re-encoding (stream copy), audio dropped (privacy)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-map", "0:v:0",
                    "-c", "copy", "-movflags", "+faststart", dst], check=True)


def write_reference_csv(path: str, row) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "parameter", "value", "unit", "instrument", "timing"])
        w.writerow([row.video_id, "HR", row.pr_bpm, "bpm", "pulse oximeter (organizer, SRMC)",
                    "single spot reading per recording; time within the clip not provided"])


def write_output_csv(path: str, tables: dict) -> None:
    """tables: condition -> list of per-second dicts (pipeline.per_second_table)."""
    cols = ["condition", "t_s", "hr_bpm", "clip_hr_bpm", "clip_hr_raw_bpm", "confidence", "flags"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for cond, rows in tables.items():
            for r in rows:
                w.writerow({"condition": COND_LABEL.get(cond, cond), **r})


def unknown_row(path: str):
    """Stand-in manifest row for a video outside Dataset/ (e.g. the organizers' private set): source size and
    frame rate from the file, everything else unknown, no reference."""
    from types import SimpleNamespace
    import cv2
    cap = cv2.VideoCapture(path)
    w, h, fps = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return SimpleNamespace(width=w or np.nan, height=h or np.nan, fps=fps or np.nan, pr_bpm=np.nan, light="",
                           skin_tone="unknown", age=np.nan, sex="unknown", group="unknown", condition="unknown",
                           task="Clip")


def _per_subject(res, arrays, row, cond, video_rel, c5info, frames=None) -> dict:
    """The six required variables for one subject recording under one condition."""
    meta = arrays.get("meta", {}) or {}
    shape = meta.get("shape") or [np.nan, np.nan]
    t = arrays["t"]
    fv = dict(file=video_rel, analysed_height=float(shape[0]), analysed_width=float(shape[1]),
              source_width=float(row.width), source_height=float(row.height), source_fps=float(row.fps),
              analysed_fps=float(1 / np.median(np.diff(t))) if len(t) > 2 else np.nan,
              n_frames=float(len(t)), duration_s=float(t[-1] - t[0]) if len(t) else 0.0,
              note="raw frames are in target_video.mp4 (stream copy of the organizer recording)")
    if frames is not None:
        fv["face_crop_frames"] = frames
    roi = dict(t=t, roi_names=np.array([str(x) for x in arrays["names"]], dtype=object), mean_rgb=arrays["rgb"],
               pixel_count=arrays["cnt"], face_box_xywh=arrays["box"], head_motion_cx_cy_scale_roll=arrays["motion"],
               face_detected=arrays["face_ok"].astype(float))
    if "kf_pts" in arrays and len(arrays.get("kf_t", [])):
        roi.update(keyframe_t=arrays["kf_t"], keyframe_roi_points_xy=arrays["kf_pts"],
                   keyframe_point_landmark_index=arrays["kf_idx"],
                   polygons="see facevitals/roi.py: REGIONS (lfh, ufh, rmal, lmal), OVAL, HOLES (MediaPipe 478-pt mesh indices)")
    ref = (dict(hr_bpm=float(row.pr_bpm), type="spot reading (pulse oximeter)", timing="not provided")
           if np.isfinite(row.pr_bpm) else dict(hr_bpm=np.nan, type="not available (video outside the dataset)",
                                                timing="not provided"))
    if res is None:
        proc = dict(clip_hr_bpm=np.nan, clip_hr_raw_bpm=np.nan, confidence=0.0, flags="NO_SIGNAL")
    else:
        proc = dict(clip_hr_bpm=res.clip_hr, clip_hr_raw_bpm=res.clip_hr_raw, confidence=res.confidence,
                    flags="|".join(res.flags), hr_track_t=res.t, hr_track_bpm=res.hr,
                    bvp_t=res.bvp_t if res.bvp_t is not None else np.zeros(0),
                    bvp=res.bvp if res.bvp is not None else np.zeros(0),
                    spectrum_bpm=res.grid, clip_spectrum=res.clip_spectrum)
    err = proc["clip_hr_bpm"] - ref["hr_bpm"]
    met = dict(abs_error_bpm=float(abs(err)) if np.isfinite(err) else np.nan,
               error_bpm=float(err) if np.isfinite(err) else np.nan)
    src = f"{int(row.width)}x{int(row.height)}" if np.isfinite(row.width) and np.isfinite(row.height) else "unknown"
    par = dict(camera_resolution=f"{src} source; analysed {int(shape[1]) if np.isfinite(shape[1]) else 0}x{int(shape[0]) if np.isfinite(shape[0]) else 0}",
               frame_rate=fv["analysed_fps"], illuminance_lux=(f"{parse_condition(cond)['c1'][0]:g} lux (simulated)" if cond.startswith("c1") else
                                {"Bright": "about 2000 lux (organizer Bright)", "Med": "about 1000 lux (organizer Med)",
                                 "Dim": "about 200 lux (organizer Dim)"}.get(str(row.light), "not recorded by organizers")),
               recording_light=str(row.light) if isinstance(row.light, str) else "not tagged",
               camera_subject_distance_cm="40-60 (organizer protocol)",
               skin_tone=str(row.skin_tone), skin_type_scale="organizer 3-level (Fair/MediumFair/Dark); Fitzpatrick not provided",
               age=float(row.age), sex=str(row.sex), group=str(row.group), condition=str(row.condition),
               task=str(row.task), constraints_applied=CONSTRAINT_DESC.get(cond, cond),
               c5_encoder=str(c5info) if c5info else "")
    return dict(facial_video=fv, roi_data=roi, reference_signal=ref, processed_signal=proc, metrics=met, params=par)


def write_mat(path: str, per_subject: dict, stress: dict | None = None) -> None:
    """per_subject: folder_name -> dict of the six variables. Writes one .mat with six struct variables keyed
    by subject folder name, plus overall metrics."""
    out = {v: {} for v in ("facial_video", "roi_data", "reference_signal", "processed_signal", "metrics", "params")}
    est, ref = [], []
    for name, d in per_subject.items():
        k = mat_key(name)
        for v in out:
            out[v][k] = d[v]
        est.append(d["processed_signal"]["clip_hr_bpm"])
        ref.append(d["reference_signal"]["hr_bpm"])
    s = summary(est, ref)
    out["metrics"]["overall"] = {k: (np.nan if v is None else v) for k, v in s.items()}
    out["metrics"]["subject_ids"] = np.array(list(per_subject), dtype=object)
    if stress:
        out["stress_tests"] = stress
    scipy.io.savemat(path, out, do_compression=True, long_field_names=True, oned_as="column")


def stress_summary(per_subject: dict) -> dict:
    est = [d["processed_signal"]["clip_hr_bpm"] for d in per_subject.values()]
    ref = [d["reference_signal"]["hr_bpm"] for d in per_subject.values()]
    s = summary(est, ref)
    return dict(overall={k: (np.nan if v is None else v) for k, v in s.items()},
                subject_ids=np.array(list(per_subject), dtype=object),
                clip_hr_bpm=np.array(est, float), reference_hr_bpm=np.array(ref, float))
