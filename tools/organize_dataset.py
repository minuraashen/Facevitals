#!/usr/bin/env python3
"""Organise the organizer (SRMC) dataset into the rule-book layout and build a de-identified manifest.

Rule book §3 ("Recommended File Naming and Folder Structure"):
- folders /Dataset/Controlled/, /Dataset/Hospital/, /Dataset/LowLight/;
- each subject record logs the raw video, the reference readings, lux, skin tone and age band.

We keep the organizer's own filenames (S_N45_Dim_Task2.MOV, ...), because the ground-truth
sheet and most likely the private test set use those IDs. Everything the filenames lack
(skin tone, condition, N/AB group, ...) goes in Dataset/subjects_manifest.csv.

The original ground-truth files are only ever read, never changed.
The manifest leaves out NAME, HEALTH ISSUES (diagnoses) and the Drive links.

Usage (run from anywhere):
  python tools/organize_dataset.py            dry run: prints the plan, changes nothing
  python tools/organize_dataset.py --apply    moves videos, writes the manifest and Dataset/move_log.csv
  python tools/organize_dataset.py --undo     moves videos back using Dataset/move_log.csv
Rerun --apply whenever new data arrives (e.g. SRMC_AB) or the ground truth is corrected.
It is idempotent.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "Dataset"
CONDITIONS = ("Controlled", "Hospital", "LowLight")
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
GT_FILES = {  # group -> CSV export of the matching sheet in PatientDetails_Normal.xlsx
    "N": "PatientDetails_Normal.xlsx - Normal.csv",
    "AB": "PatientDetails_Normal.xlsx - Abnormal.csv",
}
MANIFEST = DATASET / "subjects_manifest.csv"
MOVE_LOG = DATASET / "move_log.csv"

# Expected ground-truth columns by position. Column 0 is the video ID: its header cell is
# broken in the Normal sheet (a Drive file ID), and column 3 has no header in the Abnormal sheet.
EXPECTED_HEADER = {
    1: {"video link"}, 2: {"name"}, 3: {"gender", ""}, 4: {"age"}, 5: {"skin tone"},
    6: {"ht(cm)"}, 7: {"wt(kg)"}, 8: {"protocol"}, 9: {"spo2"}, 10: {"bp-sys"},
    11: {"bp-dia"}, 12: {"temp(f)", "tem(f)"}, 13: {"pr"}, 14: {"health issues"}, 15: {"ward"},
}
LIGHTS = {"bright": "Bright", "med": "Med", "dim": "Dim"}
TASKS = {"resting": "Resting", "task1": "Task1", "task2": "Task2", "task3": "Task3"}
# Task meanings from the training slide "Previous Setup" (pilot study protocol).
# The ground truth confirms only Task1 = "Walking".
TASK_DESC = {"Resting": "Resting", "Task1": "Brisk walk", "Task2": "Staircase climbing",
             "Task3": "Sit-ups"}
SKIN = {"fair": "Fair", "mediumfair": "MediumFair", "dark": "Dark"}

COLUMNS = [
    "video_id", "file_name", "path", "has_video", "has_gt", "group", "subject_id", "split_group",
    "condition", "light", "light_assumed", "task", "task_desc", "skin_tone", "skin_tone_subject",
    "sex", "age", "age_band", "height_cm", "weight_kg", "spo2", "bp_sys", "bp_dia", "temp_f",
    "pr_bpm", "ward_type", "ward_raw", "vitiligo", "lux", "width", "height", "fps", "frame_count",
    "duration_s", "short_clip", "codec", "orientation_deg", "size_mb", "bitrate_kbps", "split",
    "notes",
]


def parse_id(raw: str):
    """'S_N45_Dim_Task2' / 'S_AB12_Vitiligo _Resting' -> (canonical_id, group, num, light, task, extras)."""
    s = re.sub(r"\s+", "", raw)
    m = re.fullmatch(r"S_(N|AB)(\d+)_(.+)", s, flags=re.I)
    if not m:
        return None
    group, num = m.group(1).upper(), int(m.group(2))
    light = task = None
    extras = []
    for tok in m.group(3).split("_"):
        t = tok.lower()
        if t in LIGHTS and light is None:
            light = LIGHTS[t]
        elif t in TASKS and task is None:
            task = TASKS[t]
        else:
            extras.append(tok)
    parts = [p for p in [*extras, light, task] if p]  # canonical order: extras, light, task
    canon = f"S_{group}{num}_" + "_".join(parts)
    return canon, group, num, light, task, extras


def norm_ward(raw: str) -> str:
    w = re.sub(r"[\s\-/]", "", raw).upper()
    if not w or w == "NOTAPPLICABLE":
        return ""  # volunteer, not a ward patient
    if "ICU" in w:
        return "ICU"
    if "HDU" in w:
        return "HDU"
    if "RESP" in w or "TB" in w:
        return "Resp/TB"
    if "GENERAL" in w:
        return "General"
    return raw.strip()


def norm_protocol(raw: str) -> str | None:
    p = re.sub(r"\s+", "", raw).lower()
    if p == "walking":
        return "Task1"
    return TASKS.get(p)


def to_float(v: str):
    v = v.strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return "bad"


def age_band(age) -> str:
    if not isinstance(age, float):
        return ""
    for hi, band in ((18, "<18"), (30, "18-29"), (45, "30-44"), (60, "45-59"), (75, "60-74")):
        if age < hi:
            return band
    return "75+"


def fmt(v) -> str:
    if v is None or v == "bad":
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:g}"
    return str(v)


def read_gt(errors: list):
    """Returns {canonical_id: record}. Names are used only in memory, for consistency checks."""
    rows = {}
    for group, fname in GT_FILES.items():
        path = DATASET / fname
        if not path.exists():
            errors.append(f"ground-truth file missing: {path}")
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            data = list(csv.reader(f))
        header = [h.strip().lower() for h in data[0]]
        for i, ok in EXPECTED_HEADER.items():
            if i >= len(header) or header[i] not in ok:
                errors.append(f"{fname}: column {i} is {header[i] if i < len(header) else None!r}, "
                              f"expected one of {sorted(ok)} - sheet layout changed, check the script")
        for line_no, r in enumerate(data[1:], start=2):
            if not r or not r[0].strip():
                continue
            r = (r + [""] * 16)[:16]  # extra columns (e.g. the Abnormal summary block) are ignored
            pid = parse_id(r[0])
            if not pid:
                errors.append(f"{fname} line {line_no}: unparseable ID {r[0]!r}")
                continue
            canon, g, num, light, task, extras = pid
            if g != group:
                errors.append(f"{fname} line {line_no}: ID {r[0]!r} is in the wrong sheet")
            if canon in rows:
                errors.append(f"duplicate ground-truth ID {canon} ({fname} line {line_no})")
                continue
            rows[canon] = dict(raw_id=r[0].strip(), group=g, num=num, light=light, task=task,
                               extras=extras, name=r[2], sex=r[3].strip(), age=to_float(r[4]),
                               skin_raw=r[5], ht=to_float(r[6]), wt=to_float(r[7]),
                               protocol=r[8].strip(), spo2=to_float(r[9]), sys=to_float(r[10]),
                               dia=to_float(r[11]), temp=to_float(r[12]), pr=to_float(r[13]),
                               ward_raw=r[15].strip(), source=f"{fname} line {line_no}")
    return rows


def find_videos(errors: list):
    vids = {}
    for root, dirs, files in os.walk(DATASET):
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() not in VIDEO_EXT:
                continue
            pid = parse_id(p.stem)
            if not pid:
                errors.append(f"video with unparseable name: {p.relative_to(DATASET)}")
                continue
            canon = pid[0]
            if canon in vids:
                errors.append(f"same video ID twice: {vids[canon]['path']} and {p}")
                continue
            vids[canon] = dict(path=p, pid=pid)
    return vids


def video_meta(path: Path):
    try:
        import cv2
    except ImportError:
        return {}, "OpenCV not installed: video metadata skipped"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {}, "video could not be opened"
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((cc >> 8 * i) & 255) for i in range(4)).strip("\x00 ")
    rot = cap.get(getattr(cv2, "CAP_PROP_ORIENTATION_META", 48))
    ok, _ = cap.read()
    cap.release()
    size_mb = path.stat().st_size / 1e6
    dur = n / fps if fps else None
    meta = dict(width=w, height=h, fps=round(fps, 2) if fps else None, frame_count=int(n),
                duration_s=round(dur, 2) if dur else None, codec=codec,
                orientation_deg=int(rot) if rot == rot else None, size_mb=round(size_mb, 1),
                bitrate_kbps=round(size_mb * 8000 / dur) if dur else None)
    return meta, ("" if ok else "first frame could not be decoded")


def decide_condition(group: str, ward: str | None, light: str | None):
    """Returns (condition, light_assumed). ward=None means unknown (no ground-truth row)."""
    if ward:  # ward patient -> hospital recording
        return "Hospital", False
    if ward is None and group == "AB":  # every AB subject in the sheet is a ward patient
        return "Hospital", False
    if light == "Dim":
        return "LowLight", False
    if light in ("Bright", "Med"):
        return "Controlled", False
    return "Controlled", True  # volunteer clip without a light tag: assumed normal lighting


def build(errors: list, warnings: list):
    gt = read_gt(errors)
    vids = find_videos(errors)
    keys = sorted(set(gt) | set(vids), key=lambda k: (parse_id(k)[1], parse_id(k)[2], k))

    # --- subject-level consistency (names stay in memory only) ---
    by_subj = collections.defaultdict(list)
    for k, g in gt.items():
        by_subj[(g["group"], g["num"])].append(g)
    subj_skin, subj_notes = {}, collections.defaultdict(list)
    for s, recs in by_subj.items():
        skins = collections.Counter(SKIN.get(re.sub(r"\s+", "", r["skin_raw"]).lower(), r["skin_raw"].strip())
                                    for r in recs)
        subj_skin[s] = skins.most_common(1)[0][0]
        if len(skins) > 1:
            subj_notes[s].append("skin tone differs across this subject's rows: " +
                                 ", ".join(f"{k} x{v}" for k, v in skins.items()))
        names = collections.Counter(re.sub(r"[\s.]", "", r["name"]).lower() for r in recs)
        if len(names) > 1:
            odd = [r["raw_id"] for r in recs
                   if re.sub(r"[\s.]", "", r["name"]).lower() != names.most_common(1)[0][0]]
            subj_notes[s].append("name in ground truth differs on " + ", ".join(odd) +
                                 " (possible data-entry error)")
        for fld in ("sex", "age"):
            if len({r[fld] for r in recs}) > 1:
                subj_notes[s].append(f"{fld} differs across this subject's rows")
    # possible same person under two subject numbers -> share a split_group (no leakage)
    person = collections.defaultdict(set)
    for g in gt.values():
        key = (re.sub(r"[\s.]", "", g["name"]).lower(), fmt(g["age"]), g["sex"].lower())
        if key[0]:
            person[key].add((g["group"], g["num"]))
    split_group = {}
    for subjects in person.values():
        if len(subjects) > 1:
            first = min(subjects, key=lambda s: (s[0], s[1]))
            label = f"{first[0]}{first[1]:03d}"
            for s in subjects:
                split_group[s] = label
                others = sorted(f"{x[0]}{x[1]:03d}" for x in subjects if x != s)
                subj_notes[s].append("same name, age and sex as " + ", ".join(others) +
                                     " - possibly the same person, kept in one split group")

    rows, moves = [], []
    for k in keys:
        g, v = gt.get(k), vids.get(k)
        canon, group, num, light, task, extras = parse_id(k)
        notes = []
        subj = (group, num)
        notes += subj_notes.get(subj, [])
        ward = norm_ward(g["ward_raw"]) if g else None
        condition, assumed = decide_condition(group, ward, light)
        if assumed:
            notes.append("no light tag, placed in Controlled by assumption")
        if g and light and ward:
            notes.append(f"ward patient with light tag {light}, condition kept as Hospital")
        if not g:
            notes.append("no ground-truth row for this video - exclude from evaluation")
        if not v:
            notes.append("ground-truth row without a video (not downloaded yet?)")
        if g:
            p = norm_protocol(g["protocol"])
            if p != task:
                notes.append(f"PROTOCOL column says {g['protocol']!r}, filename says {task}")
            for fld in ("age", "ht", "wt", "spo2", "sys", "dia", "temp", "pr"):
                if g[fld] == "bad":
                    notes.append(f"non-numeric {fld} in ground truth")
            sp, pr, tf = g["spo2"], g["pr"], g["temp"]
            if isinstance(sp, float) and not 50 <= sp <= 100:
                notes.append("SpO2 outside 50-100")
            if isinstance(pr, float) and not 30 <= pr <= 220:
                notes.append("PR outside 30-220")
            if isinstance(tf, float) and tf < 93:
                notes.append("temperature below 93 F (likely a surface reading)")
            skin = SKIN.get(re.sub(r"\s+", "", g["skin_raw"]).lower())
            if skin is None:
                notes.append(f"unknown skin tone label {g['skin_raw']!r}")
                skin = g["skin_raw"].strip()
        meta = {}
        if v:
            meta, err = video_meta(v["path"])
            if err:
                notes.append(err)
                if "OpenCV" in err and err not in warnings:
                    warnings.append(err)
            dest = DATASET / condition / v["path"].name
            if v["path"].resolve() != dest.resolve():
                moves.append((v["path"], dest))
        if extras and any(e.lower() != "vitiligo" for e in extras):
            notes.append("extra tag(s) in ID: " + ", ".join(extras))
        dur = meta.get("duration_s")
        fps = meta.get("fps")
        if fps and fps > 90:
            notes.append(f"high frame rate ({fps} fps, slow-motion?)")
        if meta.get("orientation_deg"):
            notes.append(f"rotation metadata {meta['orientation_deg']} deg (check the frame is upright)")
        rel = ""
        if v:
            final = DATASET / condition / v["path"].name
            rel = final.relative_to(DATASET).as_posix()
        rows.append({
            "video_id": canon, "file_name": v["path"].name if v else "", "path": rel,
            "has_video": bool(v), "has_gt": bool(g), "group": group,
            "subject_id": f"{group}{num:03d}",
            "split_group": split_group.get(subj, f"{group}{num:03d}"),
            "condition": condition, "light": light or "", "light_assumed": assumed,
            "task": task or "", "task_desc": TASK_DESC.get(task or "", ""),
            "skin_tone": skin if g else "", "skin_tone_subject": subj_skin.get(subj, ""),
            "sex": g["sex"] if g else "", "age": g["age"] if g else None,
            "age_band": age_band(g["age"]) if g else "",
            "height_cm": g["ht"] if g else None, "weight_kg": g["wt"] if g else None,
            "spo2": g["spo2"] if g else None, "bp_sys": g["sys"] if g else None,
            "bp_dia": g["dia"] if g else None, "temp_f": g["temp"] if g else None,
            "pr_bpm": g["pr"] if g else None,
            "ward_type": (ward or "None (volunteer)") if g else "",
            "ward_raw": g["ward_raw"] if g else "",
            "vitiligo": any(e.lower() == "vitiligo" for e in extras), "lux": "",
            **{c: meta.get(c) for c in ("width", "height", "fps", "frame_count", "duration_s",
                                         "codec", "orientation_deg", "size_mb", "bitrate_kbps")},
            "short_clip": (dur < 20) if dur else None, "split": "",
            "notes": "; ".join(dict.fromkeys(notes)),
        })
    return rows, moves


def check_moves(moves, errors):
    seen = {}
    for src, dst in moves:
        if dst in seen:
            errors.append(f"two videos would land on {dst}: {seen[dst]} and {src}")
        seen[dst] = src
        if dst.exists():
            errors.append(f"destination already exists: {dst}")


def remove_empty_dirs():
    keep = {DATASET} | {DATASET / c for c in CONDITIONS}
    for root, dirs, files in os.walk(DATASET, topdown=False):
        p = Path(root)
        if p not in keep and not any(p.iterdir()):
            p.rmdir()


def write_manifest(rows):
    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: fmt(r[c]) for c in COLUMNS})


def summary(rows, moves):
    c = collections.Counter
    vids = [r for r in rows if r["has_video"]]
    print(f"\nvideos found: {len(vids)} | ground-truth rows: {sum(r['has_gt'] for r in rows)} | "
          f"manifest rows: {len(rows)}")
    print("videos per group x condition:",
          dict(sorted(c((r["group"], r["condition"]) for r in vids).items())))
    print("subjects with video:", len({r["subject_id"] for r in vids}),
          "| by group:", dict(c(r["group"] for r in {r["subject_id"]: r for r in vids}.values())))
    print("videos without ground truth:", [r["video_id"] for r in vids if not r["has_gt"]])
    print("ground-truth rows without video:", sum(1 for r in rows if not r["has_video"]),
          "| by group:", dict(c(r["group"] for r in rows if not r["has_video"])))
    print("light assumed (Controlled):", sum(1 for r in vids if r["light_assumed"]))
    print("short clips (<20 s):", sum(1 for r in vids if r["short_clip"]))
    print("rows with notes:", sum(1 for r in rows if r["notes"]))
    print("moves planned:", len(moves))


def undo():
    if not MOVE_LOG.exists():
        sys.exit(f"no move log at {MOVE_LOG}")
    with open(MOVE_LOG, encoding="utf-8", newline="") as f:
        log = list(csv.DictReader(f))
    for e in reversed(log):
        src, dst = DATASET / e["new_path"], DATASET / e["old_path"]
        if not src.exists():
            print("missing, skipped:", src)
            continue
        if dst.exists():
            sys.exit(f"cannot undo, {dst} exists")
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
    MOVE_LOG.rename(MOVE_LOG.with_suffix(".undone.csv"))
    print(f"moved {len(log)} files back; log renamed to {MOVE_LOG.with_suffix('.undone.csv').name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="move files and write the manifest")
    ap.add_argument("--undo", action="store_true", help="reverse the moves in Dataset/move_log.csv")
    a = ap.parse_args()
    if a.undo:
        return undo()
    errors, warnings = [], []
    rows, moves = build(errors, warnings)
    check_moves(moves, errors)
    for w in warnings:
        print("WARNING:", w)
    summary(rows, moves)
    if errors:
        print("\nERRORS (nothing was changed):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    if not a.apply:
        print("\nDry run only. Rerun with --apply to move the files and write the manifest.")
        for src, dst in moves[:10]:
            print(f"  {src.relative_to(DATASET)}  ->  {dst.relative_to(DATASET)}")
        if len(moves) > 10:
            print(f"  ... and {len(moves) - 10} more")
        return
    new_log = not MOVE_LOG.exists()
    with open(MOVE_LOG, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["old_path", "new_path"])
        for src, dst in moves:
            dst.parent.mkdir(exist_ok=True)
            os.replace(src, dst)
            w.writerow([src.relative_to(DATASET).as_posix(), dst.relative_to(DATASET).as_posix()])
    remove_empty_dirs()
    write_manifest(rows)
    print(f"\nmoved {len(moves)} videos; wrote {MANIFEST.relative_to(REPO)} and "
          f"{MOVE_LOG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
