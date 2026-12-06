"""Publication-quality figures. Every function takes plain numpy / pandas inputs and `out_path` (no extension),
saves `<out_path>.png` (300 dpi) and `<out_path>.pdf`, closes the figure and returns the PNG path (str).
Empty or all-NaN inputs produce a figure with a 'no data' note instead of raising."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Okabe-Ito colour-blind-safe palette
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.5, "grid.alpha": 0.8,
        "axes.axisbelow": True, "axes.prop_cycle": plt.cycler(color=PALETTE), "lines.linewidth": 1.5,
        "figure.dpi": 100, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "legend.frameon": False, "figure.constrained_layout.use": False,
    })


def _arr(x) -> np.ndarray:
    return np.asarray([] if x is None else x, float).ravel()


def _fig(w: float = 3.5, h: float = 3.0, **kw):
    set_style()
    return plt.subplots(figsize=(w, h), **kw)


def _no_data(ax) -> None:
    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color="#777777")


def _save(fig, out_path: str | Path) -> str:
    out = Path(str(out_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    png = str(out) + ".png"
    fig.savefig(png, dpi=300)
    fig.savefig(str(out) + ".pdf")
    plt.close(fig)
    return png


def _finite_pairs(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = _arr(a), _arr(b)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def _series(y) -> dict[str, np.ndarray]:
    return {k: _arr(v) for k, v in y.items()} if isinstance(y, Mapping) else {"": _arr(y)}


def training_curves(train_loss, val_loss, out_path, epochs=None) -> str:
    fig, ax = _fig(3.5, 2.8)
    tl, vl = _arr(train_loss), _arr(val_loss)
    if np.isfinite(tl).any() or np.isfinite(vl).any():
        ax.plot(np.arange(1, len(tl) + 1) if epochs is None else _arr(epochs)[:len(tl)], tl, label="train")
        ax.plot(np.arange(1, len(vl) + 1) if epochs is None else _arr(epochs)[:len(vl)], vl, label="validation")
        ax.legend()
    else:
        _no_data(ax)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (a.u.)")
    return _save(fig, out_path)


def val_mae_curve(val_mae, out_path, epochs=None, best_epoch: int | None = None) -> str:
    fig, ax = _fig(3.5, 2.8)
    v = _arr(val_mae)
    if np.isfinite(v).any():
        x = np.arange(1, len(v) + 1) if epochs is None else _arr(epochs)[:len(v)]
        ax.plot(x, v)
        if best_epoch is None:
            best_epoch = int(x[np.nanargmin(v)])
        if best_epoch in x:
            y = v[list(x).index(best_epoch)]
            ax.plot([best_epoch], [y], "o", color=PALETTE[1], label=f"best: {y:.2f} BPM (epoch {best_epoch})")
            ax.legend()
    else:
        _no_data(ax)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE (BPM)")
    return _save(fig, out_path)


def hr_scatter(est, ref, out_path, groups=None) -> str:
    fig, ax = _fig(3.5, 3.5)
    e, r = _finite_pairs(est, ref)
    if len(e) == 0:
        _no_data(ax)
    else:
        g = None
        if groups is not None:
            ga = np.asarray(groups).ravel()
            ea, ra = _arr(est), _arr(ref)
            if len(ga) == len(ea) == len(ra):
                g = ga[np.isfinite(ea) & np.isfinite(ra)]
        if g is None:
            ax.scatter(r, e, s=10, alpha=0.7, color=PALETTE[0], edgecolor="none")
        else:
            for i, lev in enumerate(pd.unique(g)):
                m = g == lev
                ax.scatter(r[m], e[m], s=10, alpha=0.7, color=PALETTE[i % len(PALETTE)], edgecolor="none",
                           label=str(lev))
            ax.legend(title=None)
        lo, hi = min(e.min(), r.min()) - 3, max(e.max(), r.max()) + 3
        ax.plot([lo, hi], [lo, hi], color="#555555", lw=1, ls="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        pr = np.corrcoef(e, r)[0, 1] if len(e) > 2 and e.std() > 0 and r.std() > 0 else np.nan
        ax.text(0.04, 0.96, f"r = {pr:.2f}\nMAE = {np.mean(np.abs(e - r)):.2f} BPM\nn = {len(e)}",
                transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xlabel("Reference HR (BPM)")
    ax.set_ylabel("Estimated HR (BPM)")
    return _save(fig, out_path)


def bland_altman_plot(est, ref, out_path) -> str:
    fig, ax = _fig(3.5, 3.0)
    e, r = _finite_pairs(est, ref)
    if len(e) < 2:
        _no_data(ax)
    else:
        m, d = (e + r) / 2, e - r
        bias, sd = d.mean(), d.std(ddof=1)
        ax.scatter(m, d, s=10, alpha=0.7, color=PALETTE[0], edgecolor="none")
        for y, lab, ls in [(bias, f"bias {bias:+.2f}", "-"), (bias + 1.96 * sd, f"+1.96 SD {bias + 1.96 * sd:+.2f}", "--"),
                           (bias - 1.96 * sd, f"-1.96 SD {bias - 1.96 * sd:+.2f}", "--")]:
            ax.axhline(y, color=PALETTE[1], ls=ls, lw=1, label=lab)
        ax.legend(loc="best")
    ax.set_xlabel("Mean of estimated and reference HR (BPM)")
    ax.set_ylabel("Estimated - reference HR (BPM)")
    return _save(fig, out_path)


def error_distribution(est, ref, out_path) -> str:
    set_style()
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.8))
    e, r = _finite_pairs(est, ref)
    if len(e) == 0:
        for a in axs:
            _no_data(a)
    else:
        ae = np.abs(e - r)
        axs[0].hist(ae, bins=min(30, max(5, len(ae) // 2)), color=PALETTE[0], edgecolor="white")
        axs[1].plot(np.sort(ae), np.arange(1, len(ae) + 1) / len(ae), drawstyle="steps-post")
        for t in (3, 5, 10):
            axs[1].axvline(t, color="#999999", lw=0.8, ls=":")
        axs[1].set_ylim(0, 1.02)
    axs[0].set_xlabel("Absolute error (BPM)")
    axs[0].set_ylabel("Recordings (count)")
    axs[1].set_xlabel("Absolute error (BPM)")
    axs[1].set_ylabel("Cumulative fraction")
    return _save(fig, out_path)


def per_subject_error(subject_ids, abs_error, out_path) -> str:
    fig, ax = _fig(6.5, 2.8)
    ids = np.asarray([] if subject_ids is None else subject_ids).ravel()
    err = _arr(abs_error)
    n = min(len(ids), len(err))
    df = pd.DataFrame({"s": ids[:n], "e": err[:n]}).dropna()
    if df.empty:
        _no_data(ax)
    else:
        s = df.groupby("s")["e"].mean().sort_values()
        ax.bar(np.arange(len(s)), s.values, color=PALETTE[0], width=0.8)
        ax.axhline(df["e"].mean(), color=PALETTE[1], ls="--", lw=1, label=f"all recordings: {df['e'].mean():.2f}")
        ax.legend()
        if len(s) <= 40:
            ax.set_xticks(np.arange(len(s)))
            ax.set_xticklabels([str(i) for i in s.index], rotation=90, fontsize=6)
    ax.set_xlabel("Subject (sorted by error)")
    ax.set_ylabel("Mean absolute error (BPM)")
    return _save(fig, out_path)


def bvp_waveforms(t, neural, classical, out_path, fused=None) -> str:
    traces = [("Neural", neural), ("Classical", classical)] + ([("Fused (time domain)", fused)] if fused is not None else [])
    set_style()
    fig, axs = plt.subplots(len(traces), 1, figsize=(6.5, 1.5 * len(traces) + 0.6), sharex=True)
    axs = np.atleast_1d(axs)
    tt = _arr(t)
    for i, (a, (name, y)) in enumerate(zip(axs, traces)):
        y = _arr(y)
        if len(y) == 0 or not np.isfinite(y).any():
            _no_data(a)
        else:
            x = tt[:len(y)] if len(tt) >= len(y) else np.arange(len(y))
            a.plot(x, y[:len(x)], color=PALETTE[i])
        a.set_ylabel(f"{name}\n(a.u.)")
    axs[-1].set_xlabel("Time (s)")
    return _save(fig, out_path)


def spectra_plot(freqs_hz, neural_psd, classical_psd, out_path, fused_psd=None, ref_hr_bpm: float | None = None) -> str:
    fig, ax = _fig(4.0, 2.8)
    f = _arr(freqs_hz) * 60.0
    drawn = False
    for i, (name, p) in enumerate([("Neural", neural_psd), ("Classical", classical_psd), ("Fused", fused_psd)]):
        p = _arr(p)
        if len(p) and len(p) == len(f) and np.isfinite(p).any():
            ax.plot(f, p / (np.nanmax(p) or 1.0), label=name, color=PALETTE[i])
            drawn = True
    if ref_hr_bpm is not None and np.isfinite(ref_hr_bpm):
        ax.axvline(ref_hr_bpm, color="#000000", ls="--", lw=1, label=f"Reference {ref_hr_bpm:.0f} BPM")
        drawn = True
    if drawn:
        ax.legend()
    else:
        _no_data(ax)
    ax.set_xlabel("Heart rate (BPM)")
    ax.set_ylabel("Normalised power (a.u.)")
    return _save(fig, out_path)


def _stack_plot(t, series: Mapping[str, Sequence[float]], out_path, ylabel: str, stacked: bool, ylim=None) -> str:
    fig, ax = _fig(6.0, 2.6)
    tt = _arr(t)
    ys = {k: _arr(v) for k, v in series.items() if len(_arr(v))}
    if not ys or not any(np.isfinite(v).any() for v in ys.values()):
        _no_data(ax)
    else:
        n = min(len(v) for v in ys.values())
        x = tt[:n] if len(tt) >= n else np.arange(n)
        if stacked:
            ax.stackplot(x, *[v[:n] for v in ys.values()], labels=list(ys), colors=PALETTE[:len(ys)], alpha=0.85)
        else:
            for i, (k, v) in enumerate(ys.items()):
                ax.plot(x, v[:n], label=k, color=PALETTE[i % len(PALETTE)])
        ax.legend(ncol=min(len(ys), 4), loc="upper right")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    return _save(fig, out_path)


def fusion_weights_over_time(t, weights: Mapping[str, Sequence[float]], out_path) -> str:
    """weights: name -> weight per time step (e.g. neural / classical); drawn stacked (should sum to 1)."""
    return _stack_plot(t, weights, out_path, "Fusion weight", True, (0, 1))


def quality_gates_over_time(t, gates: Mapping[str, Sequence[float]], out_path) -> str:
    """gates: name -> gate / quality value in [0, 1] per time step."""
    return _stack_plot(t, gates, out_path, "Quality gate (0-1)", False, (-0.05, 1.05))


def robustness_curves(levels, results: Mapping[str, Sequence[float]], out_path, xlabel: str,
                      ylabel: str = "MAE (BPM)", ci: Mapping[str, tuple] | None = None) -> str:
    """results: method -> metric per degradation level; ci: method -> (lo, hi) arrays (optional)."""
    fig, ax = _fig(3.8, 3.0)
    x = _arr(levels)
    drawn = False
    for i, (k, v) in enumerate(results.items()):
        v = _arr(v)
        if len(v) == len(x) and np.isfinite(v).any():
            ax.plot(x, v, marker="o", ms=4, label=k, color=PALETTE[i % len(PALETTE)])
            if ci and k in ci:
                ax.fill_between(x, _arr(ci[k][0]), _arr(ci[k][1]), alpha=0.2, color=PALETTE[i % len(PALETTE)], lw=0)
            drawn = True
    ax.legend() if drawn else _no_data(ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return _save(fig, out_path)


def _bars_ci(labels, vals, lo, hi, out_path, xlabel: str, ylabel: str, n=None) -> str:
    fig, ax = _fig(max(3.5, 0.7 * max(len(labels), 3) + 1), 3.0)
    v = _arr(vals)
    if len(v) == 0 or not np.isfinite(v).any():
        _no_data(ax)
    else:
        lo_a = _arr(lo) if lo is not None else np.full(len(v), np.nan)
        hi_a = _arr(hi) if hi is not None else np.full(len(v), np.nan)
        err = np.vstack([np.where(np.isfinite(lo_a), v - lo_a, 0), np.where(np.isfinite(hi_a), hi_a - v, 0)])
        x = np.arange(len(v))
        ax.bar(x, v, color=PALETTE[0], width=0.65)
        ax.errorbar(x, v, yerr=np.clip(err, 0, None), fmt="none", ecolor="#222222", capsize=3, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}\n(n={int(k)})" if n is not None else str(l) for l, k in
                            zip(labels, n if n is not None else labels)], rotation=0 if len(v) < 6 else 30)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return _save(fig, out_path)


def subgroup_bars(labels, mae, ci_lo, ci_hi, out_path, xlabel: str = "Subgroup", n=None) -> str:
    return _bars_ci(list(labels), mae, ci_lo, ci_hi, out_path, xlabel, "MAE (BPM)", n)


def ablation_bars(names, mae, ci_lo, ci_hi, out_path) -> str:
    return _bars_ci(list(names), mae, ci_lo, ci_hi, out_path, "Ablation variant", "MAE (BPM)")


def accuracy_vs_latency(names, latency_ms, mae, out_path, latency_label: str = "Latency per window (ms)") -> str:
    fig, ax = _fig(3.8, 3.0)
    x, y = _arr(latency_ms), _arr(mae)
    n = min(len(x), len(y), len(names))
    x, y, names = x[:n], y[:n], list(names)[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        _no_data(ax)
    else:
        ax.scatter(x[ok], y[ok], s=28, color=PALETTE[0], zorder=3)
        for xi, yi, nm in zip(x[ok], y[ok], np.asarray(names, object)[ok]):
            ax.annotate(str(nm), (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
        order = np.argsort(x[ok])
        px, py, best = [], [], np.inf
        for xi, yi in zip(x[ok][order], y[ok][order]):
            if yi < best:
                px.append(xi)
                py.append(yi)
                best = yi
        ax.step(px, py, where="post", color=PALETTE[1], lw=1, ls="--", label="Pareto front")
        ax.legend()
    ax.set_xlabel(latency_label)
    ax.set_ylabel("MAE (BPM)")
    return _save(fig, out_path)


def fused_vs_unfused_timing(timings: Mapping[str, Mapping[str, Mapping[str, float]]], out_path) -> str:
    """timings[device]['unfused'|'fused'] = dict(mean_ms, p95_ms). Grouped bars: device groups, bars per variant/statistic."""
    fig, ax = _fig(4.2, 3.0)
    devs = list(timings)
    variants = sorted({v for d in timings.values() for v in d})
    if not devs or not variants:
        _no_data(ax)
    else:
        bars = [(v, s) for v in variants for s in ("mean_ms", "p95_ms")]
        w = 0.8 / len(bars)
        for j, (v, s) in enumerate(bars):
            vals = [timings[d].get(v, {}).get(s, np.nan) for d in devs]
            ax.bar(np.arange(len(devs)) + (j - (len(bars) - 1) / 2) * w, vals, w, color=PALETTE[j % len(PALETTE)],
                   hatch="//" if s == "p95_ms" else None, edgecolor="white" if s != "p95_ms" else "#333333",
                   label=f"{v} ({'mean' if s == 'mean_ms' else 'p95'})")
        ax.set_xticks(np.arange(len(devs)))
        ax.set_xticklabels([d.upper() for d in devs])
        ax.legend()
    ax.set_xlabel("Device")
    ax.set_ylabel("Latency (ms)")
    return _save(fig, out_path)


def _line_plot(x, y, out_path, xlabel, ylabel, lo=None, hi=None) -> str:
    fig, ax = _fig(3.6, 2.9)
    xs = _arr(x)
    ys = _series(y)
    drawn = False
    for i, (k, v) in enumerate(ys.items()):
        if len(v) == len(xs) and np.isfinite(v).any():
            c = PALETTE[i % len(PALETTE)]
            ax.plot(xs, v, marker="o", ms=4, color=c, label=k or None)
            if lo is not None and hi is not None and not isinstance(y, Mapping):
                ax.fill_between(xs, _arr(lo), _arr(hi), color=c, alpha=0.2, lw=0)
            drawn = True
    if not drawn:
        _no_data(ax)
    elif any(ys):
        ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return _save(fig, out_path)


def accuracy_vs_observation_duration(durations_s, mae, out_path, ci_lo=None, ci_hi=None) -> str:
    """mae: array or {method: array}; CI band only for a single series."""
    return _line_plot(durations_s, mae, out_path, "Observation duration (s)", "MAE (BPM)", ci_lo, ci_hi)


def accuracy_vs_coverage(coverage, mae, out_path) -> str:
    """coverage: array in [0, 1]; mae: array or {method: array} (e.g. from metrics.accuracy_vs_coverage)."""
    cov = _arr(coverage) * 100
    return _line_plot(cov, mae, out_path, "Coverage (% of recordings retained)", "MAE on retained (BPM)")


def streaming_recovery(t, hr_est, confidence, out_path, hr_ref=None, corrupt_intervals=()) -> str:
    set_style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 3.8), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    tt, h, c = _arr(t), _arr(hr_est), _arr(confidence)
    if len(h) == 0 or not np.isfinite(h).any():
        _no_data(a1)
    else:
        x = tt[:len(h)] if len(tt) >= len(h) else np.arange(len(h))
        a1.plot(x, h[:len(x)], color=PALETTE[0], label="Estimated HR")
        if hr_ref is not None and len(_arr(hr_ref)):
            rr = _arr(hr_ref)
            xr = tt[:len(rr)] if len(tt) >= len(rr) else np.arange(len(rr))
            a1.plot(xr, rr, color="#000000", ls="--", lw=1, label="Reference HR")
        a1.legend(loc="upper right")
    if len(c) and np.isfinite(c).any():
        xc = tt[:len(c)] if len(tt) >= len(c) else np.arange(len(c))
        a2.plot(xc, c, color=PALETTE[2])
    else:
        _no_data(a2)
    for a in (a1, a2):
        for k, (t0, t1) in enumerate(corrupt_intervals):
            a.axvspan(t0, t1, color=PALETTE[1], alpha=0.18, lw=0, label="Corruption" if (a is a1 and k == 0) else None)
    if len(corrupt_intervals):
        a1.legend(loc="upper right")
    a1.set_ylabel("HR (BPM)")
    a2.set_ylabel("Confidence (0-1)")
    a2.set_xlabel("Time (s)")
    return _save(fig, out_path)
