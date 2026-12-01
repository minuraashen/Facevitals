"""Build the canonical manifest from the available datasets.

Run::

    python -m facevitals.datasets.manifest \
        --srmc datasets/raw/FaceVitals --srmc-timing outputs/manifests/organizer_srmc_v2_timing.csv \
        --aipex datasets/raw/rppg_biases --aipex-timing outputs/manifests/aipex_rppg_biases_timing.csv \
        --ubfc datasets/raw/UBFC --ubfc-timing outputs/manifests/ubfc_timing.csv \
        --out datasets/manifests/manifest.csv

Writes the manifest CSV and ``<out>.report.json`` (counts, exclusions, rules version, SHA-256).
The manifest holds clinical reference values per pseudonymous subject: keep it out of Git
(``datasets/manifests/`` is ignored). Timing CSVs come from ``facevitals.acquisition.inventory``;
without them the video properties stay empty and records get the ``no_timing`` flag.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from facevitals.datasets.aipex import load_aipex
from facevitals.datasets.records import ClipRecord, load_timing_csv, write_manifest
from facevitals.datasets.srmc import load_rules, load_srmc
from facevitals.datasets.ubfc import load_ubfc

__all__ = ["build_manifest", "main"]

DEFAULT_SRMC_RULES = Path("configs/datasets/srmc_rules.yaml")


def build_manifest(
    *,
    srmc_root: Path | None = None,
    srmc_rules: Path | None = DEFAULT_SRMC_RULES,
    srmc_timing: Path | None = None,
    aipex_root: Path | None = None,
    aipex_timing: Path | None = None,
    aipex_skin_check: bool = True,
    ubfc_root: Path | None = None,
    ubfc_timing: Path | None = None,
) -> tuple[list[ClipRecord], dict]:
    records: list[ClipRecord] = []
    reports: dict = {}
    if srmc_root is not None:
        rules = load_rules(srmc_rules) if srmc_rules else None
        recs, rep = load_srmc(srmc_root, rules, load_timing_csv(srmc_timing))
        records += recs
        reports["srmc"] = rep
    if aipex_root is not None:
        recs, rep = load_aipex(aipex_root, load_timing_csv(aipex_timing), aipex_skin_check)
        records += recs
        reports["aipex"] = rep
    if ubfc_root is not None:
        recs, rep = load_ubfc(ubfc_root, load_timing_csv(ubfc_timing))
        records += recs
        reports["ubfc"] = rep
    ids = [(r.dataset, r.clip_id) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate clip ids in manifest")
    return records, reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the dataset manifest.")
    parser.add_argument("--srmc", type=Path)
    parser.add_argument("--srmc-rules", type=Path, default=DEFAULT_SRMC_RULES)
    parser.add_argument("--srmc-timing", type=Path)
    parser.add_argument("--aipex", type=Path)
    parser.add_argument("--aipex-timing", type=Path)
    parser.add_argument("--ubfc", type=Path)
    parser.add_argument("--ubfc-timing", type=Path)
    parser.add_argument("--no-skin-check", action="store_true", help="skip AiPEX crop skin check")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.srmc is None and args.aipex is None and args.ubfc is None:
        parser.error("give at least one dataset (--srmc, --aipex, --ubfc)")

    records, reports = build_manifest(
        srmc_root=args.srmc, srmc_rules=args.srmc_rules, srmc_timing=args.srmc_timing,
        aipex_root=args.aipex, aipex_timing=args.aipex_timing,
        aipex_skin_check=not args.no_skin_check,
        ubfc_root=args.ubfc, ubfc_timing=args.ubfc_timing,
    )
    digest = write_manifest(records, args.out)
    report = {"manifest": str(args.out), "manifest_sha256": digest, "datasets": reports}
    report_path = args.out.with_name(args.out.name + ".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))

    for name, rep in reports.items():
        print(f"{name}: {rep['clips']} clips, {rep['subjects']} subjects, {rep['groups']} groups, "
              f"{rep['included']} included; excluded {rep['excluded_by_reason']}", file=sys.stderr)
        if rep.get("gt_rows_without_video"):
            print(f"  GT rows without video: {rep['gt_rows_without_video']}", file=sys.stderr)
        if rep.get("rule_ids_not_found"):
            print(f"  WARNING rule ids not found: {rep['rule_ids_not_found']}", file=sys.stderr)
    print(f"wrote {args.out} (sha256 {digest[:12]}) and {report_path.name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
