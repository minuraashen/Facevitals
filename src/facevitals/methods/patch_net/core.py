"""The patch network (D113, D114), the method of the app (D115): from face video to one heart rate. No PyTorch needed.

30 s of average patch colours -> change against the 2 s around each moment -> the same small filter bank on every
patch -> weights that choose the patches with a good pulse -> background and head movement are added -> a network over
time gives the pulse signal -> spectra of its 10 s windows (one per second, 21 in 30 s) -> a score for every rate ->
tracking and median of F1+. The result is shown only if the network is sure enough of it.

Input is video only. ``net.py`` is the same network in PyTorch, for training (``benchmarks/mcd_patch.py``); a test
checks that both give the same numbers. The 76,911 trained numbers are in ``FILE``, which is not in Git.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import pi
from pathlib import Path

import numpy as np

from facevitals.methods.f1_plus.core import GRID, follow

__all__ = ["COLUMNS", "FILE", "Network", "PatchHR", "PatchResult", "align", "even", "face_grid", "rate_filters"]

FILE = Path(__file__).resolve().parents[4] / "deployment/models/patch_net/patch-net-1.0.npz"
SHA256 = "5afd450964cd67b4d9d5f3a5c5798beae1cbeea113f0169a0ef47a603463a6ca"  # of the tested network (D114, D115)

RAW = 30  # evenly spaced samples per second that are kept of a recording
FS = 15  # samples per second the network reads, each the average of two
SECONDS, WINDOW = 30, 10  # length of a recording piece and of one spectrum window
T, WINDOWS = FS * SECONDS, SECONDS - WINDOW + 1
STEP = 10  # s between the 30 s pieces of a longer recording
PATCHES, SCENE = 36, 14  # 6 x 6 patches with 3 colours; background colours (9), head position, size, tilt and turn (5)
COLUMNS = 3 * PATCHES + SCENE
EYE = COLUMNS - 3  # column with the distance between the eyes
SPAN = 2 * FS + 1  # samples of the local average (about 2 s)
CLIP = 5.0  # percent; larger changes are movement, not pulse
MAX_GAP = 0.5  # s; longer gaps without a face count as missing
NEAR_HR = 5.0  # bpm, for "how sure"

CELLS, CELL_PX = 6, 32
# outer eye corners and mouth corners (MediaPipe numbers) and their fixed places in the lined-up face, 0 to 1
POINTS = (33, 263, 61, 291)
PLACES = np.array([[0.205, 0.30], [0.795, 0.30], [0.335, 0.74], [0.665, 0.74]])


# ---------------------------------------------------------------- measurements


def align(pts: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Best 2 x 3 shift + turn + resize (least squares) that takes ``pts`` to ``places``."""
    x, y = pts[:, 0], pts[:, 1]
    o, i = np.zeros(len(pts)), np.ones(len(pts))
    a = np.vstack([np.column_stack([x, -y, i, o]), np.column_stack([y, x, o, i])])
    c, s, tx, ty = np.linalg.lstsq(a, places.T.ravel(), rcond=None)[0]
    return np.array([[c, -s, tx], [s, c, ty]])


def face_grid(rgb: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray:
    """Average colour of each grid cell on the lined-up face, row by row (36 x 3); NaN without landmarks."""
    import cv2

    if landmarks is None or len(landmarks) < 468:
        return np.full((CELLS**2, 3), np.nan, np.float32)
    n = CELLS * CELL_PX
    # -0.5: cell borders lie on pixel edges, OpenCV counts from pixel centres
    face = cv2.warpAffine(rgb, align(np.asarray(landmarks, float)[list(POINTS)], PLACES * n - 0.5), (n, n),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return face.reshape(CELLS, CELL_PX, CELLS, CELL_PX, 3).mean((1, 3), dtype=np.float64).reshape(-1, 3).astype(np.float32)


def even(t: np.ndarray, v: np.ndarray, end: float) -> tuple[np.ndarray, np.ndarray]:
    """Frame values (frames x columns, NaN = missing) at ``RAW`` even samples per second from 0 to ``end``.

    Returns the samples and, per sample, whether measured frames are close by. Gaps are bridged by a straight line and
    the ends are held, so a column that was never measured is 0 everywhere.
    """
    grid = np.arange(round(end * RAW) + 1) / RAW
    out, near = np.zeros((grid.size, v.shape[1]), np.float32), np.zeros(grid.size, bool)
    for j in range(v.shape[1]):
        ok = np.isfinite(v[:, j])
        if ok.any():
            out[:, j] = np.interp(grid, t[ok], v[ok, j])
    ok = np.isfinite(v[:, : 3 * PATCHES]).all(1)
    if ok.any():
        m = t[ok]
        i = np.clip(np.searchsorted(m, grid), 1, max(m.size - 1, 1))
        if m.size > 1:
            near = (m[i] - m[i - 1] <= MAX_GAP) & (grid >= m[0] - 1 / RAW) & (grid <= m[-1] + 1 / RAW)
    return out, near


def rate_filters() -> np.ndarray:
    """(150 samples, 2 x 3 x 277): cosine and sine of a 10 s window (mean removed, Hann) at every rate, its half and double."""
    n = WINDOW * FS
    t, hann = np.arange(n) / FS, np.hanning(n)
    f = np.concatenate([GRID, GRID / 2, GRID * 2]) / 60
    w = np.concatenate([np.cos(2 * pi * f[:, None] * t), np.sin(2 * pi * f[:, None] * t)]) * hann
    return ((w - w.mean(1, keepdims=True)) * np.sqrt(2 / (hann**2).sum())).T


# ---------------------------------------------------------------- the trained network


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def _conv(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int = 1, pad: str = "constant") -> np.ndarray:
    """(n, channels in, samples) -> (n, channels out, samples); ``weight``: (out, in, length)."""
    n, channels, size = x.shape
    out, _, k = weight.shape
    side = dilation * (k // 2)
    x = np.pad(x, ((0, 0), (0, 0), (side, side)), mode=pad)
    x = x[:, :, np.arange(size)[:, None] + dilation * np.arange(k)]  # (n, channels in, samples, length)
    y = x.transpose(0, 2, 1, 3).reshape(n * size, channels * k) @ weight.reshape(out, -1).T + bias
    return y.reshape(n, size, out).transpose(0, 2, 1)


def _around(x: np.ndarray) -> np.ndarray:
    """Average of the 2 s around each sample (less at the ends)."""
    total = np.cumsum(np.pad(x, ((0, 0), (1, 0))), 1)
    i = np.arange(x.shape[1])
    a, b = np.maximum(i - SPAN // 2, 0), np.minimum(i + SPAN // 2 + 1, x.shape[1])
    return (total[:, b] - total[:, a]) / (b - a)


class Network:
    """``weights``: names and values as in ``net.PatchNet``. One 30 s piece (COLUMNS, T) -> pulse signals and scores."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = {k: np.asarray(v, float) for k, v in weights.items()}
        self.filters = rate_filters()

    def _layer(self, x: np.ndarray, name: str, dilation: int = 1, pad: str = "constant") -> np.ndarray:
        return _conv(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"], dilation, pad)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (2, T) pulse signals and (WINDOWS, rates) scores."""
        w, k = self.w, 3 * PATCHES
        x = np.asarray(x, float)
        m = _around(x)
        d = 100 * (x - m)
        patch = np.clip(d[:k] / np.maximum(m[:k], 1), -CLIP, CLIP).reshape(PATCHES, 3, T)
        eye = max(x[EYE].mean(), 1)
        scene = np.concatenate([d[k:-5] / np.maximum(m[k:-5], 1), d[-5:-2] / eye, d[-2:]])
        scene = np.clip(scene, -CLIP, CLIP)
        level = np.log(np.maximum(x[:k].mean(1), 1) / 100).reshape(PATCHES, 3)
        steady = np.concatenate([level, np.log(patch.std(-1, ddof=1) + 0.01)], 1)

        y = _silu(self._layer(patch, "first"))
        for i, dilation in enumerate((2, 4)):
            y = y + _silu(self._layer(y, f"more.{i}", dilation))
        a = np.concatenate([np.log(y.std(-1, ddof=1) + 0.01), steady], 1)
        a = np.maximum(a @ w["choose.0.weight"].T + w["choose.0.bias"], 0)
        a = _softmax(a @ w["choose.2.weight"].T + w["choose.2.bias"] + w["place"], 0)  # share of every patch, 4 ways
        z = np.einsum("pct,pl->lct", y, a).reshape(-1, T)
        z = (z - z.mean()) / np.sqrt(z.var() + 1e-5) * w["norm.weight"][:, None] + w["norm.bias"][:, None]
        z = self._layer(np.concatenate([z, scene])[None], "mix")
        for i, dilation in enumerate((1, 2, 4, 8)):
            z = z + _silu(self._layer(z, f"time.{i}", dilation))
        wave = self._layer(z, "wave")[0]
        return wave, self._scores(wave)

    def _scores(self, wave: np.ndarray) -> np.ndarray:
        windows = wave[:, np.arange(WINDOWS)[:, None] * FS + np.arange(WINDOW * FS)]
        c, s = np.split(windows @ self.filters, 2, -1)
        p = (c**2 + s**2).reshape(len(wave), WINDOWS, 3, GRID.size).transpose(1, 0, 2, 3)  # 3: the rate, its half, its double
        x = np.log(p / (p[:, :, :1].mean(-1, keepdims=True) + 1e-6) + 1e-3).reshape(WINDOWS, -1, GRID.size)
        x = np.concatenate([x, np.broadcast_to(x.mean(0), x.shape)], 1)  # each window and the average of all
        for i in range(2):
            x = _silu(self._layer(x, f"head.{i}", pad="edge"))
        return self._layer(x, "head.2")[:, 0]


# ---------------------------------------------------------------- one recording


@dataclass(frozen=True)
class PatchResult:
    hr: float           # bpm
    t: np.ndarray       # end of each 10 s window (s)
    track: np.ndarray   # tracked heart rate at those times (bpm)
    sure: float         # 0 to 1: mean share of the scores within 5 bpm of ``hr``
    ok: bool            # sure enough to show
    wave_t: np.ndarray  # the pulse signal the network made from the last 30 s
    wave: np.ndarray


class PatchHR:
    """The trained network and everything around it. ``min_sure`` comes from the training people (D114)."""

    def __init__(self, path: Path = FILE, sha256: str | None = SHA256):
        if not path.is_file():
            raise FileNotFoundError(f"The trained heart-rate network is missing: {path}\n"
                                    "It is not in Git. Copy it there from the computer it was trained on.")
        if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"{path} is not the tested network (its SHA-256 differs)")
        with np.load(path) as z:
            weights = {k: z[k] for k in z.files}
        self.min_sure = float(weights.pop("min_sure"))
        self.net = Network(weights)

    def __call__(self, t: np.ndarray, rows: np.ndarray) -> PatchResult:
        """``t``: seconds since the recording began; ``rows``: patch colours, background and movement of every frame."""
        x = even(t, rows, t[-1])[0]
        starts = np.arange(0, max((len(x) - 1) / RAW - SECONDS, 0) + 1e-6, STEP)
        waves, scores = zip(*(self.net(piece(x, a)) for a in starts))
        share = np.stack([_softmax(s, -1) for s in scores])
        when = (starts[:, None] + np.arange(WINDOWS)).astype(int)
        seconds = np.unique(when)
        p = np.array([share[when == k].mean(0) for k in seconds])  # longer recordings: the average where pieces overlap
        track = follow(seconds.astype(float), p)
        hr = float(np.median(track))
        sure = float(p[:, np.abs(GRID - hr) <= NEAR_HR].sum(1).mean())
        return PatchResult(hr, seconds + float(WINDOW), track, sure, sure >= self.min_sure,
                           starts[-1] + (np.arange(T) + 0.5) / FS, waves[-1][0])


def piece(x: np.ndarray, start: float) -> np.ndarray:
    """(COLUMNS, T): the 30 s of even samples from ``start`` (s) on, two samples averaged; the last one is held if it is short."""
    i = np.minimum(round(start * RAW) + np.arange(2 * T), len(x) - 1)
    return x[i].reshape(T, 2, -1).mean(1).T
