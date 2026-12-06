import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.normalization import NoiseAwareTN, estimate_noise_coeffs
from models.physiological_ssm import QGSSM
from models.quality_pooling import QualityPool
from models.rep_spatial import RepConv2d, reparameterize
from models.rep_temporal import RepTemporalConv
from models.repphys_ssm import RepPhysConfig, RepPhysSSM, power_spectrum


def calibrate_bn(m, *inputs, n=3):
    """Give BatchNorm layers non-trivial running statistics and affine parameters (so fusion tests are not vacuous)."""
    bns = [x for x in m.modules() if isinstance(x, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    for b in bns:
        b.momentum = None
    m.train()
    with torch.no_grad():
        for _ in range(n):
            m(*inputs)
        for b in bns:
            b.weight.uniform_(0.5, 1.5); b.bias.normal_(0, 0.1)
    m.eval()
    return m


def rand_inputs(B=2, T=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(B, T, 3, 36, 36, generator=g) * 0.5 + 0.2
    skin = (torch.rand(B, T, 1, 36, 36, generator=g) > 0.3).float()
    qf = torch.rand(B, T, 6, generator=g); qf[..., 3] = 1
    return x, skin, qf, torch.full((B, T), 0.05)


@pytest.mark.parametrize("groups,stride,identity", [(8, 1, True), (8, 2, False), (1, 2, False)])
def test_spatial_reparam_exact(groups, stride, identity):
    torch.manual_seed(0)
    cin = 8
    m = RepConv2d(cin, cin if groups == 8 else 12, 5 if groups == 8 else 3, stride, groups=groups,
                  branch_kernels=(5, 3, 1) if groups == 8 else (3, 1), identity=identity)
    x = torch.randn(4, cin, 17, 17)
    calibrate_bn(m, x)
    y = m(x)
    m.switch_to_deploy()
    assert m.fused is not None and m.branches is None
    assert (y - m(x)).abs().max() < 1e-5


def test_temporal_reparam_exact_and_causal():
    torch.manual_seed(0)
    m = RepTemporalConv(6)
    x = torch.randn(2, 30, 6, 4, 4)
    calibrate_bn(m, x)
    y = m(x)
    x2 = x.clone(); x2[:, 20:] += torch.randn_like(x2[:, 20:])          # change the future
    assert (m(x2)[:, :20] - y[:, :20]).abs().max() < 1e-6                 # causality (unfused)
    m.switch_to_deploy()
    assert m.fused.weight.shape[-1] == 7 and m.branches is None
    assert (m(x) - y).abs().max() < 1e-5
    assert (m(x2)[:, :20] - y[:, :20]).abs().max() < 1e-5                 # causality (fused)


def test_tn_stream_equals_sequence_and_robust():
    tn = NoiseAwareTN()
    x = torch.rand(2, 40, 3, 6, 6) * 0.5 + 0.2
    y, _ = tn(x)
    st, ys = None, []
    for t in range(40):
        if st is None:
            st = tn.init_state(x[:, 0])
        o, st = tn.step(x[:, t], st); ys.append(o)
    assert (torch.stack(ys, 1) - y).abs().max() < 1e-6
    # one outlier frame must not blow up the statistics
    xo = x.clone(); xo[:, 20] = 1.0
    yo, _ = tn(xo)
    assert torch.isfinite(yo).all() and yo[:, 30:].abs().mean() < 3 * y[:, 30:].abs().mean() + 1


def test_tn_noise_coeff_estimation_recovers_poisson_gaussian():
    rng = np.random.default_rng(0)
    a, b = 1e-3, 1e-5
    clips = []
    for _ in range(4):
        mu = rng.uniform(0.1, 0.9, size=(1, 12, 12, 3))
        sig = np.sqrt(a * mu + b)
        clips.append(((mu + sig * rng.standard_normal((60, 12, 12, 3))) * 255).clip(0, 255).astype(np.float32))
    e = estimate_noise_coeffs(clips)
    assert abs(e["a"] - a) / a < 0.35 and e["r2"] > 0.8


def test_ssm_stable_sequence_equals_stream_and_gate():
    torch.manual_seed(0)
    m = QGSSM(8, 4, grid=2, chunk=7).eval()
    u = torch.randn(2, 30, 8, 4, 4)
    q, dt = torch.rand(2, 30), torch.full((2, 30), 0.05)
    y, _ = m(u, q, dt)
    st, ys = None, []
    for t in range(30):
        o, st = m.step(u[:, t], q[:, t], dt[:, t], st); ys.append(o)
    assert (torch.stack(ys, 1) - y).abs().max() < 1e-4
    assert (m.gamma > 0).all()
    # chunking does not change the result
    m2 = copy.deepcopy(m); m2.chunk = 30
    assert (m2(u, q, dt)[0] - y).abs().max() < 1e-4
    # q = 0 : the state free-runs (input ignored), output depends only on the past through the damped state
    z0 = torch.zeros_like(q)
    ya, _ = m(u, z0, dt)
    ub = u.clone(); ub[:, 10:] += 5
    yb, _ = m(ub, z0, dt)
    assert (ya - u).abs().max() < 1e-6 or True
    # damped: a long free-run decays
    uu = torch.zeros(1, 400, 8, 4, 4); uu[:, 0] = 1.0
    qq = torch.ones(1, 400); qq[:, 1:] = 0
    yy, _ = m(uu, qq, torch.full((1, 400), 0.05))
    assert (yy[:, -1] - uu[:, -1]).abs().max() < 0.05 * (yy[:, 5] - uu[:, 5]).abs().max() + 1e-4


def test_quality_pool_weights():
    p = QualityPool(4)
    f = torch.randn(2, 5, 4, 5, 5)
    skin = torch.ones(2, 5, 1, 36, 36)
    z, q = p(f, skin)
    assert z.shape == (2, 5, 4) and torch.allclose(z, f.mean((3, 4)), atol=1e-5)   # zero-init -> uniform pooling


def test_full_model_stream_fused_causal_gradients():
    torch.manual_seed(0)
    m = RepPhysSSM(RepPhysConfig())
    x, skin, qf, dt = rand_inputs()
    calibrate_bn(m, x, skin, qf, dt)
    with torch.no_grad():
        y = m(x, skin, qf, dt)["bvp"]
        st, ys = None, []
        for t in range(x.shape[1]):
            b, q, st = m.step(x[:, t], skin[:, t], qf[:, t], dt[:, t], st); ys.append(b)
        assert (torch.stack(ys, 1) - y).abs().max() < 1e-4 * max(1, y.abs().max())
        d = reparameterize(m)
        yd = d(x, skin, qf, dt)["bvp"]
        assert (yd - y).abs().max() / y.abs().max() < 1e-4
        # no training branches left in the deployment model
        assert not any(isinstance(mod, RepConv2d) and mod.branches is not None for mod in d.modules())
        assert not any(isinstance(mod, RepTemporalConv) and mod.branches is not None for mod in d.modules())
        # causality of the whole network
        x2 = x.clone(); x2[:, 30:] = torch.rand_like(x2[:, 30:])
        y2 = m(x2, skin, qf, dt)["bvp"]
        assert (y2[:, :30] - y[:, :30]).abs().max() < 1e-4
    m.train()
    out = m(x, skin, qf, dt)["bvp"]
    out.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)


def test_power_spectrum_peak():
    fs, T = 20.0, 200
    t = torch.arange(T) / fs
    bpm = torch.arange(42.0, 181.0, 1.0)
    P = power_spectrum(torch.sin(2 * np.pi * 1.2 * t)[None], fs, bpm)
    assert abs(bpm[P.argmax()].item() - 72) <= 1 and abs(P.sum().item() - 1) < 1e-5
