from __future__ import annotations

import logging
import os
import random

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from utils import checkpoints as ck
from utils import metrics as M
from utils import profiling as P
from utils import visualization as V

EST = np.array([72.0, 80.0, 65.0, 90.0])
REF = np.array([70.0, 85.0, 60.0, 90.0])


def test_hr_metrics_known_values():
    m = M.hr_metrics(EST, REF, n_boot=0)
    assert m["mae"] == pytest.approx(3.0)
    assert m["rmse"] == pytest.approx(np.sqrt(13.5))
    assert m["bias"] == pytest.approx(0.5) and m["mean_signed_error"] == pytest.approx(0.5)
    sd = np.sqrt(53 / 3)
    assert m["error_sd"] == pytest.approx(sd)
    assert m["loa_hi"] == pytest.approx(0.5 + 1.96 * sd) and m["loa_lo"] == pytest.approx(0.5 - 1.96 * sd)
    assert m["mape_pct"] == pytest.approx(100 * (2 / 70 + 5 / 85 + 5 / 60) / 4)
    assert m["pearson"] == pytest.approx(np.corrcoef(EST, REF)[0, 1])
    assert m["spearman"] == pytest.approx(1.0)
    assert (m["within3_pct"], m["within5_pct"], m["within10_pct"]) == (50.0, 100.0, 100.0)
    ba = M.bland_altman(EST, REF)
    assert ba["bias"] == pytest.approx(0.5) and ba["loa_hi"] == pytest.approx(m["loa_hi"])


def test_coverage_and_failures_reported():
    est = np.array([72.0, np.nan, 65.0, 90.0, 88.0])
    ref = np.array([70.0, 85.0, 60.0, 90.0, 80.0])
    valid = np.array([True, True, True, False, True])
    m = M.hr_metrics(est, ref, valid=valid, n_boot=0)
    assert m["n_total"] == 5 and m["n_covered"] == 3
    assert m["coverage"] == pytest.approx(0.6) and m["failure_rate"] == pytest.approx(0.4)
    assert m["mae"] == pytest.approx((2 + 5 + 8) / 3)
    allfail = M.hr_metrics(np.full(3, np.nan), np.array([60.0, 70, 80]), n_boot=0)
    assert allfail["coverage"] == 0 and allfail["failure_rate"] == 1 and np.isnan(allfail["mae"])


def _synth(n_subj=20, rec=5, seed=1, shared=False):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_subj), rec)
    ref = rng.uniform(55, 110, len(g))
    off = rng.normal(0, 4, n_subj)[g]
    noise = rng.normal(0, 1 if shared else 4, len(g))
    est = ref + (off if shared else 0) + noise
    return est, ref, g


def test_bootstrap_ci_contains_point_and_clusters():
    est, ref, g = _synth(shared=True)
    m = M.hr_metrics(est, ref, groups=g, n_boot=500)
    for k in ["mae", "rmse", "pearson", "bias", "within5_pct"]:
        assert m[k + "_ci_lo"] <= m[k] <= m[k + "_ci_hi"], k
    w_cluster = m["mae_ci_hi"] - m["mae_ci_lo"]
    w_iid = M.hr_metrics(est, ref, groups=None, n_boot=500)
    assert w_cluster > (w_iid["mae_ci_hi"] - w_iid["mae_ci_lo"])


def test_paired_difference_and_subgroups():
    est, ref, g = _synth()
    a = np.abs(est - ref)
    d = M.paired_mae_difference(a, a + 1.0, g, n_boot=300)
    assert d["diff"] == pytest.approx(-1.0) and d["ci_hi"] < 0
    df = pd.DataFrame(dict(est=est, ref=ref, pid=g, age=np.repeat(np.linspace(20, 80, 20), 5),
                           cohort=np.where(g < 18, "A", "B")))
    sg = M.subgroup_metrics(df, "est", "ref", "pid", ["cohort", "age_group", "elderly", "hr_range"], n_boot=100)
    small = sg[(sg.variable == "cohort") & (sg.level == "B")].iloc[0]
    assert small["n"] == 10
    df2 = df[df.pid < 2]
    sg2 = M.subgroup_metrics(df2, "est", "ref", "pid", ["cohort"], n_boot=100)
    tiny = M.subgroup_metrics(df.iloc[:3].assign(cohort="Z"), "est", "ref", "pid", ["cohort"], n_boot=50).iloc[0]
    assert tiny["n"] == 3 and np.isnan(tiny["mae_ci_lo"]) and not np.isnan(tiny["mae"])
    assert set(M.age_group([10, 30, 59, 60, 80]).tolist()) == {"<30", "30-44", "45-59", "60-74", "75+"}
    assert M.hr_range([50, 60, 130]).tolist() == ["<60", "60-79", "120+"]
    assert len(sg2) == 1


def test_accuracy_vs_coverage():
    est = np.array([60.0, 70, 80, 90])
    ref = np.array([60.0, 70, 70, 60])
    conf = np.array([0.9, 0.8, 0.5, 0.1])
    df = M.accuracy_vs_coverage(est, ref, conf, rejected_fractions=[0, 0.25, 0.5])
    assert df["mae"].tolist() == pytest.approx([10.0, 10 / 3, 0.0])
    assert df["coverage"].tolist() == pytest.approx([1.0, 0.75, 0.5])


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))


def test_params_and_macs():
    net = Tiny()
    p = P.count_params(net)
    assert p["total"] == (3 * 4 * 9 + 4) + (4 * 2 + 2) == p["trainable"]
    r = P.count_macs(net, torch.zeros(1, 5 * 0 + 3, 8, 8))
    expected = (4 * 8 * 8) * 3 * 9 + 4 * 8 * 8 + 2 * 4
    assert r["macs"] == expected and r["flops"] == 2 * expected and r["unsupported"] == []


def test_macs_custom_and_unsupported():
    class Weird(nn.Module):
        def forward(self, x):
            return x * 2

    class Custom(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(4, 4)

        def forward(self, x):
            return self.inner(x)

    net = nn.Sequential(Weird(), Custom())
    r = P.count_macs(net, torch.zeros(2, 4))
    assert ("0", "Weird") in r["unsupported"]
    P.register_custom_macs(Custom, lambda m, i, o: 123)
    try:
        r = P.count_macs(net, torch.zeros(2, 4))
        assert r["macs"] == 123
    finally:
        P._CUSTOM.pop(Custom)


def test_misc_profiling(tmp_path):
    lat = P.latency(lambda: sum(range(2000)), warmup=2, iters=10)
    assert {"mean_ms", "median_ms", "p95_ms", "std_ms", "n"} <= set(lat) and lat["median_ms"] > 0 and lat["n"] == 10
    assert P.throughput_fps(10.0, 5) == pytest.approx(500.0)
    assert P.state_memory_bytes({"a": torch.zeros(4), "b": [torch.zeros(2, dtype=torch.float64), np.zeros(3, np.float32)]}) == 16 + 16 + 12
    f = tmp_path / "x.pt"
    torch.save({"w": torch.zeros(1000)}, f)
    assert P.checkpoint_size_mb(f) > 0.004 and P.checkpoint_size_mb({"w": torch.zeros(1000)}) > 0.004
    t = P.StageTimer()
    with t.stage("a"):
        pass
    assert t.summary()["a"]["n"] == 1
    assert P.time_stage("s", lambda: None, iters=5)["n"] == 5


def test_atomic_save_and_crash(tmp_path, monkeypatch):
    p = tmp_path / "a.pt"
    ck.atomic_save({"v": 1}, p)
    assert torch.load(p, weights_only=False) == {"v": 1}
    assert [f.name for f in tmp_path.iterdir()] == ["a.pt"]

    def boom(*a, **k):
        raise RuntimeError("crash")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(RuntimeError):
        ck.atomic_save({"v": 2}, p)
    monkeypatch.undo()
    assert torch.load(p, weights_only=False) == {"v": 1}
    assert [f.name for f in tmp_path.iterdir()] == ["a.pt"]


def test_checkpoint_manager_signature(tmp_path, caplog):
    net = nn.Linear(2, 2)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    sig = dict(model=dict(d=8), split="s1", cache="c1")
    st = ck.make_state(net, opt, None, None, 3, 1.5, {"bad": 0}, {"d": 8}, sig)
    mgr = ck.CheckpointManager(tmp_path / "run")
    assert mgr.load_latest(sig) is None
    mgr.save_latest(st)
    mgr.save_best(st)
    assert (tmp_path / "run" / "best.pt").exists()
    assert mgr.load_latest(sig)["epoch"] == 3
    with caplog.at_level(logging.WARNING):
        assert mgr.load_latest(dict(model=dict(d=8), split="s2", cache="c1")) is None
    assert "signature mismatch" in caplog.text
    assert mgr.load_latest() is not None


def test_rng_roundtrip():
    s = ck.capture_rng_state()
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    ck.restore_rng_state(s)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b


def test_history_yaml_experiment_dir(tmp_path):
    h = tmp_path / "h.csv"
    ck.append_history_csv(h, dict(epoch=1, loss=0.5))
    ck.append_history_csv(h, dict(epoch=2, loss=0.4, mae=3.0))
    df = pd.read_csv(h)
    assert list(df.columns) == ["epoch", "loss", "mae"] and len(df) == 2 and np.isnan(df.mae[0])
    ck.save_yaml(tmp_path / "c.yaml", dict(lr=np.float32(0.5), p=tmp_path))
    assert "lr: 0.5" in (tmp_path / "c.yaml").read_text()
    d1 = ck.experiment_dir(tmp_path, "exp", timestamp=False)
    d2 = ck.experiment_dir(tmp_path, "exp", timestamp=False)
    assert d1 != d2 and d1.exists() and d2.exists()
    assert ck.experiment_dir(tmp_path, "t").name.startswith("t_")


def test_plots(tmp_path):
    rng = np.random.default_rng(0)
    n = 30
    ref = rng.uniform(55, 110, n)
    est = ref + rng.normal(0, 4, n)
    est[3] = np.nan
    grp = np.where(np.arange(n) % 2, "A", "B")
    t = np.linspace(0, 10, 100)
    w = np.stack([np.abs(np.sin(t)), 1 - np.abs(np.sin(t))])
    f = np.linspace(0.5, 3, 50)
    psd = np.exp(-((f - 1.2) ** 2) / 0.05)
    out = lambda name: tmp_path / name  # noqa: E731
    calls = {
        "tc": lambda p: V.training_curves([1, 0.5, 0.3], [1.1, 0.6, 0.5], p),
        "vm": lambda p: V.val_mae_curve([5, 4, 4.5], p),
        "sc": lambda p: V.hr_scatter(est, ref, p, groups=grp),
        "ba": lambda p: V.bland_altman_plot(est, ref, p),
        "ed": lambda p: V.error_distribution(est, ref, p),
        "ps": lambda p: V.per_subject_error(np.arange(n) % 7, np.abs(est - ref), p),
        "bv": lambda p: V.bvp_waveforms(t, np.sin(t), np.cos(t), p, fused=np.sin(t)),
        "sp": lambda p: V.spectra_plot(f, psd, psd * 0.5, p, fused_psd=psd, ref_hr_bpm=72),
        "fw": lambda p: V.fusion_weights_over_time(t, {"neural": w[0], "classical": w[1]}, p),
        "qg": lambda p: V.quality_gates_over_time(t, {"snr": w[0], "motion": w[1]}, p),
        "rb": lambda p: V.robustness_curves([1, 2, 3], {"a": [3, 4, 5], "b": [2, 2, np.nan]}, p, "Lux"),
        "sb": lambda p: V.subgroup_bars(["I-II", "III-IV"], [3, 4], [2, 3], [4, 5], p, n=[10, 20]),
        "al": lambda p: V.accuracy_vs_latency(["a", "b", "c"], [1, 2, 3], [5, 4, 4.5], p),
        "ab": lambda p: V.ablation_bars(["full", "-x"], [3, 4], [2, 3], [4, 5], p),
        "ft": lambda p: V.fused_vs_unfused_timing(
            {"cpu": {"unfused": dict(mean_ms=5, p95_ms=6), "fused": dict(mean_ms=3, p95_ms=4)},
             "cuda": {"unfused": dict(mean_ms=2, p95_ms=3), "fused": dict(mean_ms=1, p95_ms=2)}}, p),
        "od": lambda p: V.accuracy_vs_observation_duration([5, 10, 20], [6, 4, 3], p, [5, 3, 2], [7, 5, 4]),
        "ac": lambda p: V.accuracy_vs_coverage([0.5, 0.8, 1.0], {"m": [2, 3, 4]}, p),
        "sr": lambda p: V.streaming_recovery(t, 70 + np.sin(t), w[0], p, hr_ref=np.full(100, 70.0),
                                             corrupt_intervals=[(3, 5)]),
    }
    for k, fn in calls.items():
        path = fn(out(k))
        assert os.path.exists(path) and path.endswith(".png"), k
        assert out(k + ".pdf").exists(), k
    # empty / NaN inputs
    empties = [lambda p: V.hr_scatter([], [], p), lambda p: V.bland_altman_plot([np.nan], [np.nan], p),
               lambda p: V.error_distribution([], [], p), lambda p: V.per_subject_error([], [], p),
               lambda p: V.training_curves([], [], p), lambda p: V.robustness_curves([], {}, p, "x"),
               lambda p: V.fused_vs_unfused_timing({}, p), lambda p: V.streaming_recovery([], [], [], p),
               lambda p: V.subgroup_bars([], [], [], [], p), lambda p: V.accuracy_vs_latency([], [], [], p)]
    for i, fn in enumerate(empties):
        assert out(f"e{i}.pdf").parent.exists() and os.path.exists(fn(out(f"e{i}")))
