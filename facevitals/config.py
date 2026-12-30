"""All tunable parameters in one place. Values cite docs/literature_review.md (docs/13) or the SP Cup measurements in
docs/14 (archived on the base_architecture branch). Choices that were selected on the organizer data are starting
values only and are re-validated on public data (docs/research_plan.md §2, §5); config/method.json overrides them."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"
LANDMARKER_TASK = MODELS / "face_landmarker.task"


@dataclass
class FrontEndConfig:
    landmark_hz: float = 10.0          # landmarker call rate; interpolated in between (docs/13 §5, [43])
    detect_max_side: int = 480         # detection copy size (landmarker works on its own face crop)
    min_conf: float = 0.4              # MediaPipe detection / presence / tracking confidence
    dark_luma: float = 90.0            # below this mean luma, retry detection on a CLAHE copy (detection only, §8)
    one_euro_mincut: float = 1.0       # One-Euro landmark smoothing (docs/13 §5, [43])
    one_euro_beta: float = 0.05
    hold_s: float = 0.5                # hold last landmarks this long when the face is lost
    crop_face_px: int = 192            # face crop width for ROI means (area-averaged; mean preserved)
    skin_chroma_tol: int = 12          # YCrCb gate around the face's median Cr/Cb (adaptive, skin-tone independent)
    skin_min_keep: float = 0.3         # if the gate keeps less than this fraction, skip it
    max_fps: float = 30.0              # >max_fps sources are box-averaged into 1/max_fps bins


@dataclass
class BackEndConfig:
    band_lo_hz: float = 0.65           # 39 bpm: covers bradycardia down to 40 bpm (method.json: 0.5)
    band_hi_hz: float = 3.0            # 180 bpm (rule book)
    bpm_lo: float = 40.0
    bpm_hi: float = 180.0
    proj_win_s: float = 1.6            # POS / CHROM window (docs/13 §3, [14 App.])
    win_s: float = 10.0                # spectral window (docs/13 §4)
    hop_s: float = 1.0
    grid_bpm: float = 0.5              # zero-padded spectral grid
    methods: tuple = ("chrom", "pos")  # projections fused
    method_weights: tuple = (0.7, 0.3)
    rois: tuple = ("skin", "lfh", "ufh", "rmal", "lmal")
    skin_floor: float = 0.4            # minimum weight of the full-skin ROI in the fusion
    skin_roi: str = "gated"            # "gated": face oval minus holes with the adaptive chroma gate (default)
                                       # "geometric": the ungated, eroded full-face region "fskin" (ablation; from
                                       # origin/round1-setup-lahiru D50)
                                       # "frozen": the same polygon as "gated" with a per-subject skin model fitted
                                       # once and frozen (origin/round1-preprocessing). Both need traces
                                       # extracted after 30 Dec 2026.
    roi_softmax_db: float = 3.0        # temperature of the SNR-based ROI weighting (dB)
    coherence: bool = False            # in-phase cross-spectral fusion of sub-ROIs (Architecture C), CV-gated
    regress: tuple = ("bg", "motion")  # artefact references regressed out per window
    regress_ridge: float = 0.0         # ridge penalty (0 = ordinary least squares)
    ref_min_corr: float = 0.0          # per-window correlation gate on the references (0 = off; dsp.regress_out)
    gop_comb: str = "regress"          # "regress" | "comb" | "off": codec frame-type pumping (C5), docs/14 §3
    prior_gamma: float = 0.0           # exponent of the population HR prior (0 = raw physics only)
    prior_mu: float = 89.0             # set from the TRAINING split only
    prior_sd: float = 15.0
    track_sigma_bpm: float = 3.0       # Viterbi transition SD per 1 s step
    track_jump: float = 1e-3           # uniform floor so the tracker can re-lock
    clip_estimator: str = "posterior"  # "posterior" | "track_median" | "first10" | "last10"
    # peak selection (label-free; defaults reproduce the frozen behaviour)
    fusion: str = "sum"                # "sum" (weighted mean of spectra) | "geo" (weighted geometric mean:
                                       # a peak must be present in most ROIs/methods to win)
    harmonic_weight: float = 0.0       # credit a candidate rate f with its 2nd-harmonic power at 2f
                                       # (wide-band spectrum, only below Nyquist); 0 = off
    # where the confidence-gated population prior acts (pipeline.finalise)
    prior_mode: str = "window"         # "window": prior^gamma on every window spectrum inside the track (v2)
                                       # "clip": clip-level shrinkage, final = w*raw + (1-w)*mu, w = conf^shrink_k (v3)
    shrink_k: float = 1.0              # "clip" mode: exponent of the confidence weight
    shrink_keep: float = 1.01          # "clip" mode: confidence >= this keeps the raw estimate unchanged (>1: never)


@dataclass
class C1Config:
    baseline_lux: float = 2000.0       # light level at which e_per_dn holds = the organizer's Bright recordings
                                       # (training session: Dim ~200, Med ~1000+, Bright ~2000+ lux, docs/11 §4).
                                       # The phones auto-exposed every recording, so a simulated scene depends only on
                                       # the target lux. (Was 300 until 2 Dec 2026: that mislabelled 333 lux as "50".)
    e_per_dn: float = 40.0             # electrons per 8-bit DN at baseline exposure. RE-DERIVE before publication
                                       # (docs/research_plan.md §4.2). SP Cup calibration (docs/14 §3): chosen so the
                                       # auto mode at ~1/9 of baseline light adds ~3.7 DN temporal noise in mid-grey,
                                       # matching the organizer Dim clips (3-4 DN vs 1-2 DN in Bright, measured);
                                       # 1/9 ~ Dim/Bright = 200/2000 lux, consistent with baseline_lux = 2000
    read_noise_e: float = 3.0
    max_gain: float = 8.0              # ISO cap for the auto-exposure variant


@dataclass
class C5Config:
    kbps: int = 500
    fps: float = 10.0
    max_side: int = 640                # sender downscales before encoding ([19]: downsample before compressing)
    bframes: int = 0                   # low-latency streaming encode (no B-frames: removes fs/4 pumping, docs/14)
    preset: str = "medium"
    tune: str = ""                     # x264 --tune ("" = none)
    x264_params: str = ""              # extra x264 options, e.g. "no-dct-decimate=1"
    temporal_avg: bool = True          # sender averages the source frames of each 1/fps period before encoding
                                       # (= full-period shutter of a 10 fps camera). Frame dropping aliases
                                       # >5 Hz noise into the pulse band: raw MAE 17.3 vs 12.7 (docs/14 §6.4)


@dataclass
class Config:
    front: FrontEndConfig = field(default_factory=FrontEndConfig)
    back: BackEndConfig = field(default_factory=BackEndConfig)
    c1: C1Config = field(default_factory=C1Config)
    c5: C5Config = field(default_factory=C5Config)

    def to_dict(self) -> dict:
        return asdict(self)
