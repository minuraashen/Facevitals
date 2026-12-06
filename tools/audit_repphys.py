#!/usr/bin/env python3
"""Dataset audit for the RepPhys-SSM pipeline: label matching, cache integrity, tracking coverage, label range.

Nothing is silently dropped: every manifest row (video and/or ground-truth row) gets a status, written to
results/audit/dataset_audit.csv with an aggregate summary in audit_summary.json. No names or diagnoses are used.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from datasets.metadata import audit_labels, build_split_table, check_leakage, cohort_overlap, load_manifest
from datasets.preprocessing import cache_dir, verify_cache_file
from facevitals.config import FrontEndConfig


def main():
    out = REPO / "results" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    m = load_manifest()
    cdir = cache_dir(REPO / "cache" / "repphys", asdict(FrontEndConfig()))
    rows = []
    for r in m.itertuples():
        row = dict(video_id=r.video_id, has_video=r.has_video, has_gt=r.has_gt, group=r.group, condition=r.condition, task=r.task,
                   pr_bpm=r.pr_bpm, duration_s=r.duration_s, short_clip=r.short_clip, notes=r.notes if isinstance(r.notes, str) else "")
        f = cdir / f"{r.video_id}.npz"
        if r.has_video and not r.has_gt:
            row["status"] = "excluded_no_label"
        elif r.has_gt and not r.has_video:
            row["status"] = "excluded_no_video"
        elif not f.exists():
            row["status"] = "failed_no_cache"
        else:
            ok, why = verify_cache_file(f)
            if not ok:
                row["status"] = f"failed_corrupt_cache:{why}"
            else:
                d = np.load(f)
                cnt = d["cnt"][:, 0] > 0
                row.update(status="ok", frames=len(d["t"]), face_found_frac=float(cnt.mean()),
                           mean_sat=float(np.nanmean(d["sat"])), mean_luma=float(np.nanmean(d["luma"])))
                if cnt.mean() < 0.5:
                    row["status"] = "warn_low_face_coverage"
        if r.has_gt and np.isfinite(r.pr_bpm) and not (42 <= r.pr_bpm <= 180):
            row["label_out_of_band"] = True
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "dataset_audit.csv", index=False)
    t = build_split_table(m)
    check_leakage(t)
    summ = dict(n_rows=len(df), status_counts=df.status.str.split(":").str[0].value_counts().to_dict(),
                labels=audit_labels(t), cohort_overlap=cohort_overlap(),
                splits=t.split.value_counts().to_dict(), split_groups={k: int(v) for k, v in t.groupby("split").split_group.nunique().items()},
                low_face_coverage=df[df.status == "warn_low_face_coverage"].video_id.tolist(),
                label_out_of_band=df[df.get("label_out_of_band", False) == True].video_id.tolist(), leakage="none (checked per split_group and subject_id)")
    json.dump(summ, open(out / "audit_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
