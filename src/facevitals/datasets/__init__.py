"""Dataset adapters (organizer SRMC, AiPEX, UBFC-rPPG), canonical manifest and frozen splits.

Reference values in records are for supervision/evaluation only, never inference inputs.
Command-line entry points: ``python -m facevitals.datasets.manifest`` and
``python -m facevitals.datasets.splits`` (not imported here, so ``-m`` runs cleanly).
"""

from facevitals.datasets.aipex import load_aipex
from facevitals.datasets.records import MANIFEST_COLUMNS, ClipRecord, read_manifest, write_manifest
from facevitals.datasets.srmc import load_rules, load_srmc
from facevitals.datasets.ubfc import load_ubfc, load_ubfc_reference

__all__ = [
    "MANIFEST_COLUMNS",
    "ClipRecord",
    "load_aipex",
    "load_rules",
    "load_srmc",
    "load_ubfc",
    "load_ubfc_reference",
    "read_manifest",
    "write_manifest",
]
