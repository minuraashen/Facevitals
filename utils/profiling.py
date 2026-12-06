"""Efficiency metrics: parameters, MACs/FLOPs, checkpoint size, recurrent-state memory, latency, GPU memory.

MAC conventions (inference, one forward pass at the given input shape):
  Conv{1,2,3}d : numel(out) * (C_in / groups) * prod(kernel)
  Linear       : numel(out) * in_features
  BatchNorm / LayerNorm / GroupNorm : numel(out)   (one scale-shift per element)
  AvgPool / AdaptiveAvgPool         : numel(in)    (one add per input element)
  FLOPs = 2 * MACs. Pointwise activations, pooling max, dropout, reshape are counted as 0 (listed in
  ZERO_COST). Tensor ops written inside `forward` (matmul, einsum, scans) are invisible to hooks:
  custom modules must be registered with `register_custom_macs`, otherwise they are reported in
  `unsupported`. Counting is only done for modules that were actually executed.
"""
from __future__ import annotations

import io
import os
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import numpy as np
import torch
from torch import nn

MacsFn = Callable[[nn.Module, tuple, Any], int]
_CUSTOM: dict[type, MacsFn] = {}

ZERO_COST: tuple[type, ...] = (
    nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh, nn.Softmax, nn.Hardswish,
    nn.Hardsigmoid, nn.ELU, nn.Dropout, nn.Dropout2d, nn.Identity, nn.Flatten, nn.Unflatten,
    nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.ZeroPad2d,
    nn.ConstantPad1d, nn.ReflectionPad1d, nn.ReplicationPad1d, nn.Upsample)


def register_custom_macs(module_cls: type, fn: MacsFn) -> None:
    """Declare MACs of a module class: fn(module, inputs_tuple, output) -> int. Its children are not counted again."""
    _CUSTOM[module_cls] = fn


def count_params(model: nn.Module) -> dict[str, int]:
    return dict(trainable=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                total=int(sum(p.numel() for p in model.parameters())))


def _numel(x: Any) -> int:
    if isinstance(x, torch.Tensor):
        return x.numel()
    if isinstance(x, (tuple, list)):
        return sum(_numel(i) for i in x)
    return 0


def _builtin_macs(m: nn.Module, inp: tuple, out: Any) -> int | None:
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return out.numel() * (m.in_channels // m.groups) * int(np.prod(m.kernel_size))
    if isinstance(m, nn.Linear):
        return out.numel() * m.in_features
    if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm, nn.GroupNorm)):
        return out.numel()
    if isinstance(m, (nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d, nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d,
                      nn.AdaptiveAvgPool3d)):
        return _numel(inp[0])
    return None


def count_macs(model: nn.Module, example_inputs: Any, kwargs: dict | None = None,
               extra_zero_cost: tuple[type, ...] = ()) -> dict:
    """Return dict(macs, flops, unsupported, per_module). `unsupported` lists (name, class) of executed modules whose
    cost is unknown (leaf modules or modules with own parameters, not built-in and not registered)."""
    inputs = example_inputs if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
    zero = ZERO_COST + tuple(extra_zero_cost)
    per_module: dict[str, int] = {}
    called: set[str] = set()
    state = dict(depth=0)
    handles = []

    for name, m in model.named_modules():
        custom = type(m) in _CUSTOM
        known = _builtin_macs_known(m)

        def pre(mod, args, name=name, custom=custom):
            if custom:
                state["depth"] += 1

        def post(mod, args, out, name=name, custom=custom, known=known):
            if custom:
                state["depth"] -= 1
            if state["depth"] > 0:
                return
            if custom:
                per_module[name] = per_module.get(name, 0) + int(_CUSTOM[type(mod)](mod, args, out))
            elif known:
                per_module[name] = per_module.get(name, 0) + int(_builtin_macs(mod, args, out))
            else:
                called.add(name)

        handles.append(m.register_forward_pre_hook(pre))
        handles.append(m.register_forward_hook(post))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(*inputs, **(kwargs or {}))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    mods = dict(model.named_modules())
    unsupported = []
    for name in sorted(called):
        m = mods[name]
        if name == "" or isinstance(m, zero) or type(m) in _CUSTOM:
            continue
        leaf = len(list(m.children())) == 0
        own_params = len(list(m.parameters(recurse=False))) > 0
        if leaf or own_params:
            unsupported.append((name, type(m).__name__))
    macs = int(sum(per_module.values()))
    return dict(macs=macs, flops=2 * macs, unsupported=unsupported, per_module=per_module)


def _builtin_macs_known(m: nn.Module) -> bool:
    return isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear, nn.modules.batchnorm._BatchNorm, nn.LayerNorm,
                          nn.GroupNorm, nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d, nn.AdaptiveAvgPool1d,
                          nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d))


def checkpoint_size_mb(path_or_state_dict: str | os.PathLike | dict) -> float:
    """File size in MB (1e6 bytes) for a path, or the serialised size of an in-memory state dict."""
    if isinstance(path_or_state_dict, (str, os.PathLike)):
        return os.path.getsize(path_or_state_dict) / 1e6
    buf = io.BytesIO()
    torch.save(path_or_state_dict, buf)
    return buf.getbuffer().nbytes / 1e6


def state_memory_bytes(state_tree: Any) -> int:
    """Sum of tensor / ndarray bytes (numel * element_size) in a nested dict / list / tuple."""
    if isinstance(state_tree, torch.Tensor):
        return state_tree.numel() * state_tree.element_size()
    if isinstance(state_tree, np.ndarray):
        return int(state_tree.nbytes)
    if isinstance(state_tree, dict):
        return sum(state_memory_bytes(v) for v in state_tree.values())
    if isinstance(state_tree, (list, tuple)):
        return sum(state_memory_bytes(v) for v in state_tree)
    return 0


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def latency(fn: Callable[[], Any], warmup: int = 20, iters: int = 200, device: str = "cpu",
            sync: bool = True) -> dict[str, float]:
    """Wall-clock per-call latency (ms) of a zero-argument callable using time.perf_counter. On CUDA the device is
    synchronised before and after every timed call. Wrap the call in torch.no_grad yourself if needed."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    do_sync = sync and device == "cuda"
    for _ in range(warmup):
        fn()
    _sync(device if do_sync else "cpu")
    t = np.empty(iters)
    for i in range(iters):
        if do_sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if do_sync:
            torch.cuda.synchronize()
        t[i] = (time.perf_counter() - t0) * 1e3
    return dict(mean_ms=float(t.mean()), median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)),
                std_ms=float(t.std(ddof=1)) if iters > 1 else float("nan"), n=int(iters))


def peak_gpu_memory_mb(fn: Callable[[], Any]) -> float:
    """Peak allocated CUDA memory (MB, 2^20 bytes) during one call; NaN if CUDA is unavailable."""
    if not torch.cuda.is_available():
        return float("nan")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20


def throughput_fps(latency_ms: float, frames_per_call: float) -> float:
    """frames per second = frames_per_call / (latency_ms / 1000)."""
    return float(frames_per_call / (latency_ms / 1e3)) if latency_ms > 0 else float("nan")


def _summ(t_ms: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(t_ms, float)
    if len(a) == 0:
        return dict(mean_ms=float("nan"), median_ms=float("nan"), p95_ms=float("nan"), n=0)
    return dict(mean_ms=float(a.mean()), median_ms=float(np.median(a)), p95_ms=float(np.percentile(a, 95)),
                n=int(len(a)))


def time_stage(name: str, fn: Callable[[], Any], iters: int = 100, warmup: int = 5,
               device: str = "cpu") -> dict[str, Any]:
    """Time one pipeline stage; returns dict(name, mean_ms, median_ms, p95_ms, n)."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        ts.append((time.perf_counter() - t0) * 1e3)
    return dict(name=name, **_summ(ts))


class StageTimer:
    """Collect named stage timings: `with timer.stage('landmarks'): ...`; `timer.summary()` -> {name: stats}."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.times: dict[str, list[float]] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        _sync(self.device)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            _sync(self.device)
            self.times.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)

    __call__ = stage

    def summary(self) -> dict[str, dict[str, float]]:
        return {k: _summ(v) for k, v in self.times.items()}
