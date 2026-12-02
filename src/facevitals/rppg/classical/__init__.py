"""Classical rPPG methods: GREEN, POS, CHROM, OMIT (Experiment 2 candidate; ICA later). Each maps T x 3 RGB to a T pulse signal."""

from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.classical.extract import METHODS, extract_waveform
from facevitals.rppg.classical.green import green
from facevitals.rppg.classical.omit import omit
from facevitals.rppg.classical.pos import POS_PROJECTION, pos

__all__ = ["METHODS", "POS_PROJECTION", "chrom", "extract_waveform", "green", "omit", "pos"]
