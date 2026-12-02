"""Vital-sign estimators on top of shared rPPG waveforms (Round 1: HR)."""

from facevitals.vitals.hr import ROI_COMBINATIONS, HrEstimator, HrUpdate, RoiHr, combine_rois
from facevitals.vitals.quality import QUALITY_FEATURES, QualityGate

__all__ = ["QUALITY_FEATURES", "ROI_COMBINATIONS", "HrEstimator", "HrUpdate", "QualityGate", "RoiHr", "combine_rois"]
