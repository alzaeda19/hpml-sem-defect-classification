"""Roofline helpers: FLOP and byte estimates, arithmetic intensity, A100 hardware table.

FLOP convention
---------------
`count_flops` returns FLOPs with one multiply-add counted as TWO floating point
operations (flops = 2 * MACs). fvcore and thop both report MACs and call them
"flops"; we convert so that the numbers are directly comparable with the NVIDIA
datasheet TFLOPS peaks (which are also 2 * MAC/s). `FlopReport.macs` keeps the raw
multiply-add count. `FlopReport.counter` says which counter produced the number:
"fvcore", "thop" or "hooks" (the built-in fallback). The hook counter covers Conv2d
(incl. grouped / depthwise), Linear, and the two attention matmuls (QK^T and AV) of
timm-style `Attention` modules and `nn.MultiheadAttention`; BatchNorm, activations,
pooling and LayerNorm are ignored, which is the usual roofline convention (they are
memory-bound elementwise ops that contribute bytes, not FLOPs, and the byte estimate
does include them).

Bytes moved
-----------
`estimate_bytes` = weight bytes read once per forward + for every leaf module the
input activation read and output activation written, each multiplied by the dtype
size. This is an upper bound for a framework that materialises every intermediate
(eager PyTorch) and an over-estimate for fused backends (TensorRT, torch.compile),
which is exactly the gap the roofline plot is meant to show.

Hardware table
--------------
`HARDWARE` holds NVIDIA A100 datasheet values (NVIDIA A100 Tensor Core GPU datasheet,
"A100 40GB PCIe / SXM" and "A100 80GB" columns): FP32 19.5 TFLOPS, TF32 Tensor Core
156 TFLOPS, BF16 / FP16 Tensor Core 312 TFLOPS, INT8 Tensor Core 624 TOPS (all dense,
without structured sparsity), HBM2 bandwidth 1,555 GB/s (40 GB) and 2,039 GB/s
(80 GB). The ridge point for each precision is peak_flops / bandwidth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch
from torch import nn

DTYPE_BYTES = {"fp32": 4, "tf32": 4, "bf16": 2, "fp16": 2, "int8": 1}

# NVIDIA A100 datasheet values (dense). flops in FLOP/s, bandwidth in bytes/s.
HARDWARE: dict[str, dict[str, Any]] = {
    "A100-40GB": {
        "peak_flops": {"fp32": 19.5e12, "tf32": 156e12, "bf16": 312e12, "fp16": 312e12, "int8": 624e12},
        "bandwidth_bytes_per_s": 1555e9,
        "memory_gb": 40,
        "source": "NVIDIA A100 Tensor Core GPU datasheet",
    },
    "A100-80GB": {
        "peak_flops": {"fp32": 19.5e12, "tf32": 156e12, "bf16": 312e12, "fp16": 312e12, "int8": 624e12},
        "bandwidth_bytes_per_s": 2039e9,
        "memory_gb": 80,
        "source": "NVIDIA A100 Tensor Core GPU datasheet",
    },
}


def ridge_point(hardware: str = "A100-40GB", precision: str = "fp32") -> float:
    """Arithmetic intensity (FLOP/byte) at which the roofline turns from memory to compute bound."""
    hw = HARDWARE[hardware]
    return hw["peak_flops"][precision] / hw["bandwidth_bytes_per_s"]


@dataclass
class FlopReport:
    flops: float            # 2 * MACs, per forward of the given batch
    macs: float
    params: int
    counter: str            # "fvcore" | "thop" | "hooks"
    batch_size: int
    img_size: int
    per_module: dict[str, float] = field(default_factory=dict)  # module name -> MACs
    uncounted_types: list[str] = field(default_factory=list)

    @property
    def flops_per_image(self) -> float:
        return self.flops / max(1, self.batch_size)

    @property
    def gflops_per_image(self) -> float:
        return self.flops_per_image / 1e9


# --------------------------------------------------------------------------------------
# Hook-based MAC counter
# --------------------------------------------------------------------------------------
def _conv_macs(m: nn.Conv2d, out: torch.Tensor) -> float:
    kh, kw = m.kernel_size
    cin_per_group = m.in_channels // m.groups
    return float(out.numel() * kh * kw * cin_per_group)


def _linear_macs(m: nn.Linear, out: torch.Tensor) -> float:
    return float(out.numel() * m.in_features)


def _attention_macs(m: nn.Module, inp: torch.Tensor) -> float:
    """QK^T and AV for a timm-style Attention(x: [B, N, C]) block: 2 * B * N * N * C MACs.
    The qkv and proj Linear layers inside are counted by the Linear hook."""
    if inp.dim() != 3:
        return 0.0
    b, n, c = inp.shape
    return float(2 * b * n * n * c)


def _is_timm_attention(m: nn.Module) -> bool:
    return type(m).__name__ in ("Attention", "WindowAttention") and hasattr(m, "num_heads") and hasattr(m, "qkv")


def _count_with_hooks(model: nn.Module, x: torch.Tensor) -> tuple[float, dict[str, float], list[str]]:
    per_module: dict[str, float] = {}
    uncounted: set[str] = set()
    handles = []
    known_leaf = (nn.Conv2d, nn.Linear)

    def mk(name: str, m: nn.Module):
        def hook(mod, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(mod, nn.Conv2d):
                per_module[name] = per_module.get(name, 0.0) + _conv_macs(mod, o)
            elif isinstance(mod, nn.Linear):
                per_module[name] = per_module.get(name, 0.0) + _linear_macs(mod, o)
            elif isinstance(mod, nn.MultiheadAttention):
                q = inp[0]
                if q.dim() == 3:
                    if mod.batch_first:
                        b, n, c = q.shape
                    else:
                        n, b, c = q.shape
                    # in-proj, out-proj and the two attention matmuls (nn.MHA has no Linear children)
                    per_module[name] = per_module.get(name, 0.0) + float(b * n * c * c * 4 + 2 * b * n * n * c)
            elif _is_timm_attention(mod):
                per_module[name] = per_module.get(name, 0.0) + _attention_macs(mod, inp[0])
        return hook

    for name, m in model.named_modules():
        if isinstance(m, known_leaf) or isinstance(m, nn.MultiheadAttention) or _is_timm_attention(m):
            handles.append(m.register_forward_hook(mk(name, m)))
        elif len(list(m.children())) == 0 and sum(p.numel() for p in m.parameters(recurse=False)) > 0:
            uncounted.add(type(m).__name__)
    try:
        with torch.inference_mode():
            model(x)
    finally:
        for h in handles:
            h.remove()
    return sum(per_module.values()), per_module, sorted(uncounted)


def count_flops(model: nn.Module, img_size: int = 224, batch_size: int = 1, device: str | torch.device = "cpu",
                prefer: Sequence[str] = ("fvcore", "thop", "hooks")) -> FlopReport:
    """Count FLOPs (2 * MACs) for one forward pass of `[batch_size, 3, img_size, img_size]`.

    Tries the counters in `prefer` order; the report's `counter` field records the one
    that produced the number. fvcore and thop are optional dependencies (not installed
    on the dev box); the hook counter always works.
    """
    model = model.eval().to(device)
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    params = sum(p.numel() for p in model.parameters())
    last_err: Optional[Exception] = None
    for name in prefer:
        try:
            if name == "fvcore":
                from fvcore.nn import FlopCountAnalysis  # type: ignore

                fca = FlopCountAnalysis(model, x)
                fca.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
                macs = float(fca.total())  # fvcore counts one fused multiply-add as one "flop"
                per_mod = {k: float(v) for k, v in fca.by_module().items() if v}
                return FlopReport(2.0 * macs, macs, params, "fvcore", batch_size, img_size, per_mod)
            if name == "thop":
                from thop import profile  # type: ignore

                macs, _ = profile(model, inputs=(x,), verbose=False)
                return FlopReport(2.0 * float(macs), float(macs), params, "thop", batch_size, img_size)
            if name == "hooks":
                macs, per_mod, uncounted = _count_with_hooks(model, x)
                return FlopReport(2.0 * macs, macs, params, "hooks", batch_size, img_size, per_mod, uncounted)
        except ImportError as exc:
            last_err = exc
            continue
    raise RuntimeError(f"no FLOP counter available: {last_err}")


# --------------------------------------------------------------------------------------
# Bytes and intensity
# --------------------------------------------------------------------------------------
@dataclass
class BytesReport:
    weight_bytes: float
    activation_bytes: float
    input_bytes: float
    output_bytes: float
    dtype: str
    batch_size: int

    @property
    def total_bytes(self) -> float:
        return self.weight_bytes + self.activation_bytes + self.input_bytes + self.output_bytes

    @property
    def total_bytes_per_image(self) -> float:
        # Weights are read once per batch, activations scale with the batch.
        return self.total_bytes / max(1, self.batch_size)


def estimate_bytes(model: nn.Module, img_size: int = 224, batch_size: int = 1, dtype: str = "fp32",
                   weight_dtype: Optional[str] = None, device: str | torch.device = "cpu") -> BytesReport:
    """Weights read once + every leaf module's input read and output written, in `dtype`."""
    act_size = DTYPE_BYTES[dtype]
    w_size = DTYPE_BYTES[weight_dtype or dtype]
    model = model.eval().to(device)
    weight_bytes = float(sum(p.numel() for p in model.parameters()) * w_size)
    weight_bytes += float(sum(b.numel() for b in model.buffers()) * w_size)
    act_elems = 0
    handles = []

    def hook(mod, inp, out):
        nonlocal act_elems
        for t in inp:
            if isinstance(t, torch.Tensor):
                act_elems += t.numel()
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for t in outs:
            if isinstance(t, torch.Tensor):
                act_elems += t.numel()

    for m in model.modules():
        if len(list(m.children())) == 0:
            handles.append(m.register_forward_hook(hook))
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    try:
        with torch.inference_mode():
            y = model(x)
    finally:
        for h in handles:
            h.remove()
    return BytesReport(weight_bytes, float(act_elems * act_size), float(x.numel() * act_size),
                       float(y.numel() * act_size), dtype, batch_size)


def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    return flops / bytes_moved if bytes_moved > 0 else float("inf")


@dataclass
class RooflinePoint:
    flops: float
    bytes_moved: float
    time_s: float
    intensity: float               # FLOP / byte
    achieved_flops_per_s: float
    achieved_gflops: float
    achieved_bandwidth_gb_s: float
    bound: str = ""                # "memory" | "compute" (needs hardware)
    attainable_flops_per_s: float = 0.0
    efficiency: float = 0.0        # achieved / attainable


def roofline_point(flops: float, bytes_moved: float, measured_time_s: float,
                   hardware: Optional[str] = None, precision: str = "fp32") -> RooflinePoint:
    """Place one measurement on the roofline.

    `flops` and `bytes_moved` are for the SAME unit of work that `measured_time_s` timed
    (one batch, or one image with the per-image latency). With `hardware` given, also
    reports whether the point sits under the memory or the compute roof and the
    fraction of the attainable peak that was reached.
    """
    if measured_time_s <= 0:
        raise ValueError("measured_time_s must be > 0")
    ai = arithmetic_intensity(flops, bytes_moved)
    achieved = flops / measured_time_s
    pt = RooflinePoint(flops=flops, bytes_moved=bytes_moved, time_s=measured_time_s, intensity=ai,
                       achieved_flops_per_s=achieved, achieved_gflops=achieved / 1e9,
                       achieved_bandwidth_gb_s=bytes_moved / measured_time_s / 1e9)
    if hardware:
        hw = HARDWARE[hardware]
        peak = hw["peak_flops"][precision]
        bw = hw["bandwidth_bytes_per_s"]
        attainable = min(peak, bw * ai)
        pt.attainable_flops_per_s = attainable
        pt.efficiency = achieved / attainable if attainable > 0 else 0.0
        pt.bound = "memory" if ai < peak / bw else "compute"
    return pt


def model_roofline_summary(model: nn.Module, latency_s: float, batch_size: int, img_size: int = 224,
                           dtype: str = "fp32", hardware: str = "A100-40GB", precision: Optional[str] = None,
                           device: str | torch.device = "cpu") -> dict[str, Any]:
    """Convenience: FLOPs + bytes + roofline point for a (model, measured batch latency)."""
    fr = count_flops(model, img_size, batch_size, device=device)
    br = estimate_bytes(model, img_size, batch_size, dtype=dtype, device=device)
    pt = roofline_point(fr.flops, br.total_bytes, latency_s, hardware, precision or dtype)
    return {
        "counter": fr.counter, "params": fr.params, "gflops_per_image": fr.gflops_per_image,
        "bytes_per_image_mb": br.total_bytes_per_image / 1e6, "intensity": pt.intensity,
        "achieved_tflops": pt.achieved_flops_per_s / 1e12, "bound": pt.bound, "efficiency": pt.efficiency,
        "hardware": hardware, "precision": precision or dtype, "batch_size": batch_size,
    }


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------
def plot_roofline(points: Sequence[tuple[str, RooflinePoint]], out_path: Optional[str] = None,
                  hardware: str = "A100-40GB", precisions: Sequence[str] = ("fp32", "tf32", "bf16", "int8"),
                  title: Optional[str] = None) -> Optional[str]:
    """Draw the A100 roofline (one roof per precision) with labelled measured points.

    Returns the written path, or None when matplotlib is not installed (a message is
    printed and nothing is raised, so a bench run never fails because of plotting).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[roofline] matplotlib not installed; skipping plot")
        return None
    import numpy as np

    hw = HARDWARE[hardware]
    bw = hw["bandwidth_bytes_per_s"]
    ai = np.logspace(-1, 4, 400)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = {"fp32": "#4c72b0", "tf32": "#55a868", "bf16": "#c44e52", "fp16": "#c44e52", "int8": "#8172b2"}
    for prec in precisions:
        peak = hw["peak_flops"][prec]
        roof = np.minimum(peak, bw * ai)
        ax.plot(ai, roof / 1e12, color=colors.get(prec, "gray"), lw=1.5,
                label=f"{prec} roof ({peak / 1e12:.0f} TFLOPS, ridge {peak / bw:.0f} FLOP/B)")
    for label, pt in points:
        ax.scatter([pt.intensity], [pt.achieved_flops_per_s / 1e12], s=45, zorder=5)
        ax.annotate(label, (pt.intensity, pt.achieved_flops_per_s / 1e12), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("Achieved throughput (TFLOP/s)")
    ax.set_title(title or f"Roofline, {hardware} ({bw / 1e9:.0f} GB/s HBM)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path = out_path or "roofline.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


__all__ = [
    "HARDWARE", "DTYPE_BYTES", "FlopReport", "BytesReport", "RooflinePoint", "count_flops", "estimate_bytes",
    "arithmetic_intensity", "roofline_point", "ridge_point", "model_roofline_summary", "plot_roofline",
]
