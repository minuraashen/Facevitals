"""Build the Round 1 submission zip for the official SPS platform.

    python tools/package_submission.py [--slides deck.pptx] [--demo demo.mp4] [--dataset-docs folder]

Layout (one top folder; see submission/README.md):
    Voxel_FaceVitals_Round1/
      README.md                      (submission/README.md)
      process_round1.py  process_round1.m  app_round1.py  requirements.txt
      facevitals/*.py  config/round1_frozen.json  models/face_landmarker.task
      report.pdf  slides.pptx  demo_video.mp4
      Round1_Baseline/               (4 .mat files + one folder per test recording)
      dataset_docs/                  (optional)

The zip contains organizer videos: it goes to the official platform only, never anywhere public.
Ground-truth sheets, the subject manifest and the splits are refused even if they end up in a source folder.
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOP = "Voxel_FaceVitals_Round1"
OUT_DEFAULT = REPO / "outputs" / "submission" / f"{TOP}.zip"

CODE = ["process_round1.py", "process_round1.m", "app_round1.py", "requirements.txt",
        "config/round1_frozen.json", "models/face_landmarker.task"]
MAT_FILES = ["Round1_Baseline_None.mat", "Round1_LowLight_C1.mat", "Round1_LowResolution_C4.mat",
             "Round1_LowBandwidth_C5.mat"]
SUBJECT_FILES = {"target_video.mp4", "reference_signal.csv", "processed_output.csv"}
FORBIDDEN = ["*PatientDetails*", "*subjects_manifest*", "*splits_round1*", "*.xlsx", "move_log.csv",
             "*.npz", "__pycache__", "*.pyc", ".venv"]
STORED = {".mp4", ".mat", ".task", ".pdf", ".pptx", ".mov", ".zip", ".png", ".jpg"}   # already compressed


def forbidden(rel: str) -> bool:
    return any(fnmatch.fnmatch(part, pat) for part in Path(rel).parts for pat in FORBIDDEN)


def collect(a) -> tuple[list[tuple[Path, str]], list[str]]:
    """(source, path inside the zip) pairs, and the list of problems that stop the build."""
    items, problems = [], []

    def add(src: Path, arc: str):
        if not src.is_file():
            problems.append(f"missing: {src}")
        elif forbidden(arc):
            problems.append(f"refused (ground truth / private / cache): {arc}")
        else:
            items.append((src, f"{TOP}/{arc}"))

    add(REPO / "submission" / "README.md", "README.md")
    for rel in CODE:
        add(REPO / rel, rel)
    for f in sorted((REPO / "facevitals").glob("*.py")):
        add(f, f"facevitals/{f.name}")
    add(REPO / "report" / "main.pdf", "report.pdf")
    if a.slides:
        add(Path(a.slides), "slides.pptx")
    if a.demo:
        add(Path(a.demo), "demo_video.mp4")
    if a.dataset_docs:
        root = Path(a.dataset_docs)
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            add(f, f"dataset_docs/{f.relative_to(root).as_posix()}")

    rb = REPO / "Round1_Baseline"
    for m in MAT_FILES:
        add(rb / m, f"Round1_Baseline/{m}")
    subjects = sorted(p for p in rb.iterdir() if p.is_dir())
    for d in subjects:
        names = {p.name for p in d.iterdir()}
        if names != SUBJECT_FILES:
            problems.append(f"{d.name}: expected {sorted(SUBJECT_FILES)}, found {sorted(names)}")
        for n in sorted(names & SUBJECT_FILES):
            add(d / n, f"Round1_Baseline/{d.name}/{n}")
    extra = [p.name for p in rb.iterdir() if p.is_file() and p.name not in MAT_FILES]
    if extra:
        problems.append(f"unexpected files in Round1_Baseline/: {extra}")
    if len(subjects) != a.expect_subjects:
        problems.append(f"{len(subjects)} subject folders in Round1_Baseline/, expected {a.expect_subjects}")

    # Stale-output checks: the report and the .mat files must be newer than what produced them.
    pdf, tex = REPO / "report" / "main.pdf", REPO / "report" / "main.tex"
    if pdf.is_file() and tex.is_file() and pdf.stat().st_mtime < tex.stat().st_mtime:
        problems.append("report/main.pdf is older than main.tex: recompile the report")
    frozen = (REPO / "config" / "round1_frozen.json").stat().st_mtime
    if any((rb / m).is_file() and (rb / m).stat().st_mtime < frozen for m in MAT_FILES):
        problems.append("Round1_Baseline .mat files are older than config/round1_frozen.json: regenerate them")
    return items, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", help="slide deck exported as .pptx")
    ap.add_argument("--demo", help="demo video (.mp4)")
    ap.add_argument("--dataset-docs", help="folder with the dataset documentation (self-attestation, recording)")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--expect-subjects", type=int, default=55)
    ap.add_argument("--dry-run", action="store_true", help="check and list, do not write the zip")
    a = ap.parse_args()

    items, problems = collect(a)
    if problems:
        print("Not packaged:\n  " + "\n  ".join(problems))
        sys.exit(1)
    missing = [n for n, v in (("slides.pptx", a.slides), ("demo_video.mp4", a.demo),
                              ("dataset_docs/", a.dataset_docs)) if not v]
    total = sum(s.stat().st_size for s, _ in items)
    print(f"{len(items)} files, {total / 1e9:.2f} GB")
    if a.dry_run:
        for _, arc in items:
            if "/Round1_Baseline/Subject" not in arc:
                print("  " + arc)
        print(f"  ... plus {sum('/Round1_Baseline/Subject' in arc for _, arc in items)} subject files")
    else:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".zip.part")
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
            for i, (src, arc) in enumerate(items, 1):
                mode = zipfile.ZIP_STORED if src.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
                z.write(src, arc, compress_type=mode)
                if i % 25 == 0 or i == len(items):
                    print(f"  {i}/{len(items)}", flush=True)
        with zipfile.ZipFile(tmp) as z:                       # verify every CRC before replacing the old zip
            bad = z.testzip()
            names = z.namelist()
        if bad or len(names) != len(items):
            sys.exit(f"verification failed ({bad or 'file count'}); kept {tmp}")
        tmp.replace(out)
        print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB), verified")
    if missing:
        print("Not included yet: " + ", ".join(missing) + " (rerun with the options to add them)")


if __name__ == "__main__":
    main()
