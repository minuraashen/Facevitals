"""Adapter for the organizer SRMC dataset (Normal ``S_N*`` + Abnormal ``S_AB*``).

Reads the two ground-truth sheets and the video folders, drops private columns immediately
(names, health issues, Drive links, ward), applies automatic checks and the per-clip rules in
``configs/datasets/srmc_rules.yaml``, and returns one ``ClipRecord`` per video.

Names are used only transiently to flag a subject whose rows carry different names; they are
never stored, returned or printed.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from facevitals.acquisition.inventory import find_videos
from facevitals.datasets.records import ClipRecord, TimingInfo

__all__ = ["GT_SHEETS", "SrmcRules", "load_rules", "load_srmc", "parse_clip_id", "read_gt_sheet"]

GT_SHEETS = {
    "N": "PatientDetails_Normal.xlsx - Normal.csv",
    "AB": "PatientDetails_Normal.xlsx - Abnormal.csv",
}
#: Columns never kept (upper-case, whitespace-stripped header names).
PRIVATE_COLUMNS = {"NAME", "HEALTH ISSUES", "VIDEO LINK", "WARD"}
#: Header spellings seen in the sheets -> canonical name.
HEADER_ALIASES = {"TEM(F)": "TEMP(F)"}
SKIN_TONE_SCHEME = "SRMC 3-level (Dark / Medium Fair / Fair)"
LIGHTING = ("Bright", "Med", "Dim")

_ID_RE = re.compile(r"^(S_(?:N|AB)\d+)_(.+)$")
_TASK_RE = re.compile(r"^(Resting|Task\d)$")
_NUMERIC = {"PR": "hr_bpm", "SpO2": "spo2", "BP-SYS": "bp_sys", "BP-DIA": "bp_dia",
            "TEMP(F)": "temp_f", "AGE": "age"}


# ---------------------------------------------------------------- rules


@dataclass
class SrmcRules:
    version: str = "none"
    hr_band_bpm: tuple[float, float] = (42.0, 180.0)
    min_duration_s: float = 20.0
    exclude: list[tuple[str, list[str]]] = field(default_factory=list)
    same_person_groups: list[list[str]] = field(default_factory=list)
    flags: list[tuple[str, list[str]]] = field(default_factory=list)


def load_rules(path: str | Path) -> SrmcRules:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return SrmcRules(
        version=str(data.get("rules_version", "unversioned")),
        hr_band_bpm=tuple(float(x) for x in data.get("hr_band_bpm", (42, 180))),
        min_duration_s=float(data.get("min_duration_s", 20)),
        exclude=[(e["reason"], list(e["clips"])) for e in data.get("exclude", [])],
        same_person_groups=[list(g) for g in data.get("same_person_groups", [])],
        flags=[(f["flag"], list(f["clips"])) for f in data.get("flags", [])],
    )


# ---------------------------------------------------------------- sheet reading


@dataclass
class _Sheet:
    rows: dict[str, dict[str, str]]  # clip_id -> non-private fields
    names: dict[str, str]  # clip_id -> normalized name key (transient, never output)
    notes: list[str]


def _normalize_header(header: list[str]) -> tuple[list[str], list[str]]:
    out, notes = [], []
    for i, raw in enumerate(header):
        name = raw.strip().upper() if i else "ID"
        name = HEADER_ALIASES.get(name, name)
        if name == "" and i > 0 and out[i - 1] == "NAME":
            name = "GENDER"
            notes.append("gender column had no header")
        if raw.strip().upper() in HEADER_ALIASES:
            notes.append(f"column {raw.strip()!r} read as {name!r}")
        out.append(name)
    return out, notes


def read_gt_sheet(path: str | Path) -> _Sheet:
    """Read one GT sheet. Private columns are discarded row by row; only a name key is kept
    transiently for the consistency check."""
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header, notes = _normalize_header(next(reader))
        canon = {h.upper(): h for h in ("ID", "GENDER", "AGE", "SKIN TONE", "HT(CM)", "WT(KG)",
                                        "PROTOCOL", "SPO2", "BP-SYS", "BP-DIA", "TEMP(F)", "PR")}
        unnamed_with_values = Counter()
        rows: dict[str, dict[str, str]] = {}
        names: dict[str, str] = {}
        for raw in reader:
            values = [v.strip() for v in raw] + [""] * (len(header) - len(raw))
            record = dict(zip(header, values, strict=False))
            clip_id = record.get("ID", "")
            if not clip_id:
                if any(values):
                    notes.append("row without ID skipped")
                continue
            for i, h in enumerate(header):
                if h == "" and values[i]:
                    unnamed_with_values[i] += 1
            if clip_id in rows:
                notes.append(f"duplicate GT row {clip_id} (first kept)")
                continue
            names[clip_id] = " ".join(record.get("NAME", "").lower().split())
            rows[clip_id] = {
                _canonical(k): v for k, v in record.items()
                if k and k not in PRIVATE_COLUMNS and k.upper() in canon
            }
    if unnamed_with_values:
        notes.append(f"{len(unnamed_with_values)} unnamed column(s) with values ignored")
    return _Sheet(rows, names, notes)


def _canonical(key: str) -> str:
    return {"SPO2": "SpO2", "HT(CM)": "HT(cm)", "WT(KG)": "WT(kg)"}.get(key, key)


def parse_clip_id(clip_id: str) -> tuple[str, str, str, str]:
    """``S_N47_Med_Task1`` -> (subject, lighting, task, note). Unknown tokens go to ``note``."""
    m = _ID_RE.match(clip_id.strip())
    if not m:
        raise ValueError(f"unrecognized SRMC clip id {clip_id!r}")
    subject, rest = m.groups()
    lighting, task, notes = "", "", []
    for token in (t.strip() for t in rest.split("_")):
        if not token:
            continue
        if token in LIGHTING and not lighting:
            lighting = token
        elif _TASK_RE.match(token) and not task:
            task = token
        else:
            notes.append(token)
    return subject, lighting, task, " ".join(notes)


# ---------------------------------------------------------------- adapter


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value


def _majority(values: list[str]) -> str:
    counts = Counter(values)
    return min(counts, key=lambda v: (-counts[v], v))


def _groups(subjects: set[str], linked: list[list[str]]) -> dict[str, str]:
    parent = {s: s for s in subjects}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for members in linked:
        present = [m for m in members if m in parent]
        for m in present[1:]:
            parent[find(m)] = find(present[0])
    members_of: dict[str, list[str]] = defaultdict(list)
    for s in subjects:
        members_of[find(s)].append(s)
    return {s: "srmc:" + "+".join(sorted(members_of[find(s)])) for s in subjects}


def load_srmc(
    root: str | Path,
    rules: SrmcRules | None = None,
    timing: dict[str, TimingInfo] | None = None,
) -> tuple[list[ClipRecord], dict]:
    """Records for every SRMC video under ``root`` plus a report (IDs and counts only)."""
    root = Path(root)
    rules = rules or SrmcRules()
    timing = timing or {}
    report: dict = {"dataset": "srmc", "rules_version": rules.version, "sheet_notes": {}}

    gt: dict[str, dict[str, str]] = {}
    names: dict[str, str] = {}
    for part, sheet in GT_SHEETS.items():
        path = root / sheet
        if not path.is_file():
            report["sheet_notes"][part] = ["sheet missing"]
            continue
        parsed = read_gt_sheet(path)
        report["sheet_notes"][part] = parsed.notes
        gt.update(parsed.rows)
        names.update(parsed.names)

    videos: dict[str, str] = {}
    for p in find_videos(root):
        rel = p.relative_to(root)
        if not rel.parts[0].startswith("SRMC_"):
            continue  # e.g. old/ releases
        stem = p.stem.strip()
        if stem in videos:
            raise ValueError(f"video {stem!r} found twice: {videos[stem]} and {rel}")
        videos[stem] = rel.as_posix()

    report["gt_rows_without_video"] = sorted(set(gt) - set(videos))
    subjects = {parse_clip_id(c)[0] for c in videos}
    group_of = _groups(subjects, rules.same_person_groups)

    # subject-level consistency from GT rows (skin tone majority, name key majority)
    by_subject: dict[str, list[str]] = defaultdict(list)
    for clip_id in gt:
        by_subject[parse_clip_id(clip_id)[0]].append(clip_id)
    skin_majority, name_majority = {}, {}
    for subject, clips in by_subject.items():
        skin_majority[subject] = _majority([gt[c].get("SKIN TONE", "") for c in clips])
        name_majority[subject] = _majority([names[c] for c in clips])

    records: list[ClipRecord] = []
    for clip_id in sorted(videos):
        subject, lighting, task, note = parse_clip_id(clip_id)
        rec = ClipRecord(
            dataset="srmc", clip_id=clip_id, subject_id=subject, group_id=group_of[subject],
            roi_layout="full_frame", video_path=videos[clip_id],
            lighting=lighting, task=task, condition_note=note,
            label_type="per_clip_reading", skin_tone_scheme=SKIN_TONE_SCHEME,
        )
        row = gt.get(clip_id)
        if row is None:
            rec.exclude("no_gt")
        else:
            rec.protocol = row.get("PROTOCOL", "")
            rec.gender = row.get("GENDER", "")
            for column, attr in _NUMERIC.items():
                text = row.get(column, "")
                value = _number(text)
                if value is None and text:
                    rec.add_flag(f"invalid_{attr}")
                setattr(rec, attr, value)
            rec.skin_tone = skin_majority[subject]
            subject_tones = {gt[c].get("SKIN TONE", "") for c in by_subject[subject]}
            if len(subject_tones) > 1:
                rec.add_flag("skin_tone_inconsistent")
            if names[clip_id] != name_majority[subject]:
                rec.add_flag("name_inconsistent_in_subject")
            if rec.hr_bpm is None:
                rec.exclude("no_hr")
            elif not rules.hr_band_bpm[0] <= rec.hr_bpm <= rules.hr_band_bpm[1]:
                rec.exclude("hr_outside_band")

        t = timing.get(rec.video_path)
        rec.apply_timing(t)
        if t is not None:
            if t.possibly_high_speed:
                rec.exclude("suspected_high_speed")
            if t.duration_s is not None and t.duration_s < rules.min_duration_s:
                rec.add_flag("short_clip")
            if t.meets_task1_baseline is False:
                rec.add_flag("below_task1_baseline")
        records.append(rec)

    by_id = {r.clip_id: r for r in records}
    unknown: set[str] = set()
    for reason, clips in rules.exclude:
        for c in clips:
            (by_id[c].exclude(reason) if c in by_id else unknown.add(c))
    for flag, clips in rules.flags:
        for c in clips:
            (by_id[c].add_flag(flag) if c in by_id else unknown.add(c))
    unknown |= {s for g in rules.same_person_groups for s in g if s not in subjects}
    report["rule_ids_not_found"] = sorted(unknown)
    report["clips"] = len(records)
    report["subjects"] = len(subjects)
    report["groups"] = len(set(group_of.values()))
    report["included"] = sum(r.included for r in records)
    report["excluded_by_reason"] = dict(Counter(r.exclusion_reason for r in records if not r.included))
    report["flag_counts"] = dict(Counter(f for r in records for f in r.flags))
    return records, report
