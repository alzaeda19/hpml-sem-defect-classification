"""Quantization-aware training helpers.

Three distinct things live here. Read this before using any of them.

A. `prepare_qat` / `convert_qat`: torch.ao FX graph mode QAT (prepare_qat_fx /
   convert_fx) with an eager-mode QuantStub/DeQuantStub fallback. `convert_qat`
   produces a CPU INT8 model (fbgemm / x86 / qnnpack kernels). This is the path for the
   PTQ-vs-QAT accuracy comparison. It is CPU-only and is NOT evidence of GPU speed.

B. `prepare_for_export`: takes an FX QAT-prepared model (fake-quant nodes still in the
   graph), disables observers and freezes BN so the legacy ONNX exporter emits
   QuantizeLinear / DequantizeLinear pairs. Verified on this box for resnet18 and
   efficientnet_b0 (see docs/EXPORT_FEASIBILITY.md). Depends on torch.ao's qconfig
   machinery, so it needs a working CPU quantized engine at prepare time.

C. `insert_fake_quant` / `calibrate_fake_quant`: a minimal, backend-independent
   fake-quant path. Conv2d and Linear modules are wrapped so that their input
   activation and weight pass through `torch.fake_quantize_per_tensor_affine` (or the
   per-channel variant for weights). It does not touch torch.backends.quantized at all,
   trains with the straight-through estimator, and exports to ONNX Q/DQ with the legacy
   exporter. This is the export-grade path for TensorRT explicit-precision INT8: every
   Conv/Linear input and weight carries a Q/DQ pair, which is exactly the pattern
   TensorRT fuses into INT8 kernels. The model stays a float model on every device.

Path B and path C both yield Q/DQ ONNX. Prefer C for the TensorRT engine because it has
no dependency on CPU backend quirks (qnnpack and the version-1 fused observers fail on
this box) and its quantization scheme (symmetric int8 weights, per-channel on the output
axis) matches what TensorRT expects. Path A/B stay for the CPU accuracy study.
"""
from __future__ import annotations

import copy
import os
import sys
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

_SUPPORTED_BACKENDS = ("fbgemm", "x86", "qnnpack")
_QAT_PATH_ATTR = "_semdefect_qat_path"
_QAT_BACKEND_ATTR = "_semdefect_qat_backend"


def _log(msg: str) -> None:
    print(f"[semdefect.quant.qat] {msg}", file=sys.stderr)


def available_backends() -> list[str]:
    try:
        return list(torch.backends.quantized.supported_engines)
    except Exception:
        return []


def set_backend(backend: str) -> None:
    """Select the torch.ao CPU quantized engine or raise a clear error."""
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(f"backend must be one of {_SUPPORTED_BACKENDS}, got {backend!r}")
    engines = available_backends()
    if backend not in engines:
        raise RuntimeError(
            f"torch.ao backend {backend!r} is not available on this box (supported: {engines})"
        )
    torch.backends.quantized.engine = backend


def qat_path(model: nn.Module) -> str | None:
    """Return 'fx', 'eager' or None depending on how `prepare_qat` prepared this model."""
    return getattr(model, _QAT_PATH_ATTR, None)


# ----------------------------------------------------------------------------------------
# A. torch.ao QAT (FX graph mode with eager fallback)
# ----------------------------------------------------------------------------------------


class _EagerQATWrapper(nn.Module):
    """QuantStub -> model -> DeQuantStub for eager-mode QAT when FX tracing fails.

    Eager mode does not fuse Conv+BN+ReLU and does not rewrite tensor arithmetic
    (residual adds, SiLU gating in EfficientNet) into quantized functionals, so the
    converted INT8 model may fail at forward time on such networks. The prepared
    (fake-quant) wrapper is still usable for training and for export.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        from torch.ao.quantization import DeQuantStub, QuantStub

        self.quant = QuantStub()
        self.model = model
        self.dequant = DeQuantStub()

    def forward(self, x):
        return self.dequant(self.model(self.quant(x)))


def _warn_nonfinite_scales(model: nn.Module) -> int:
    """Warn when fake-quant scales are nan/inf.

    This happens with freshly initialised timm ResNets: `zero_init_last=True` sets the
    last BN gamma of every block to 0, the fused Conv+BN weight becomes all zero, and the
    per-channel weight fake-quant divides 0 by 0. Trained checkpoints do not have this
    problem; tests build resnet18 with `zero_init_last=False`.
    """
    bad = [n for n, b in model.named_buffers() if n.endswith("scale") and not torch.isfinite(b).all()]
    if bad:
        _log(
            f"prepare_qat: {len(bad)} fake-quant scale buffers are non-finite (first: {bad[0]}). "
            "Zero weights (e.g. timm zero_init_last BN gamma) break per-channel fake quant; use a trained "
            "checkpoint or create the model with zero_init_last=False."
        )
    return len(bad)


def prepare_qat(
    model: nn.Module,
    example_input: torch.Tensor,
    backend: str = "fbgemm",
    qconfig_version: int = 0,
    force_eager: bool = False,
) -> nn.Module:
    """Insert fake-quant modules for QAT. Returns a model in train mode.

    Tries FX graph mode first (`prepare_qat_fx` with
    `get_default_qat_qconfig_mapping(backend, version)`). If symbolic tracing or
    preparation raises, falls back to eager mode with a QuantStub/DeQuantStub wrapper.
    The chosen path is printed to stderr and recorded on the returned module; read it
    with `qat_path(model)`.

    `qconfig_version=0` is the default on purpose: version 1 uses fused
    moving-average observers whose `convert_fx` fails on torch 2.14 CPU with
    "zero_point must be between quant_min and quant_max" for the classifier weight.
    """
    set_backend(backend)
    from torch.ao.quantization import get_default_qat_qconfig, get_default_qat_qconfig_mapping

    model = copy.deepcopy(model)
    model.train()
    example_input = example_input.detach()
    if example_input.shape[0] < 2:
        # Training-mode BatchNorm needs more than one value per channel.
        example_input = example_input.repeat(2, *([1] * (example_input.dim() - 1)))

    if not force_eager:
        try:
            from torch.ao.quantization.quantize_fx import prepare_qat_fx

            qmap = get_default_qat_qconfig_mapping(backend, qconfig_version)
            prepared = prepare_qat_fx(model, qmap, (example_input,))
            with torch.no_grad():
                prepared(example_input)
            _warn_nonfinite_scales(prepared)
            setattr(prepared, _QAT_PATH_ATTR, "fx")
            setattr(prepared, _QAT_BACKEND_ATTR, backend)
            _log(f"prepare_qat: FX graph mode, backend={backend}, qconfig version={qconfig_version}")
            return prepared
        except Exception as exc:  # noqa: BLE001 - we want the fallback whatever FX throws
            _log(f"prepare_qat: FX path failed ({type(exc).__name__}: {str(exc)[:160]}), falling back to eager")

    wrapper = _EagerQATWrapper(model)
    wrapper.qconfig = get_default_qat_qconfig(backend, qconfig_version)
    wrapper.train()
    torch.ao.quantization.prepare_qat(wrapper, inplace=True)
    with torch.no_grad():
        wrapper(example_input)
    setattr(wrapper, _QAT_PATH_ATTR, "eager")
    setattr(wrapper, _QAT_BACKEND_ATTR, backend)
    _log(f"prepare_qat: eager mode (QuantStub/DeQuantStub), backend={backend}")
    return wrapper


def convert_qat(model: nn.Module) -> nn.Module:
    """Convert a `prepare_qat` model into a CPU INT8 model (fbgemm / x86 / qnnpack).

    The result runs on CPU only. Its forward maps [B,3,H,W] -> [B,6] like the float
    model. Use it for the accuracy comparison, never as a GPU speed proxy.
    """
    path = qat_path(model)
    if path is None:
        raise ValueError("convert_qat expects a model returned by prepare_qat")
    backend = getattr(model, _QAT_BACKEND_ATTR, None)
    if backend:
        set_backend(backend)
    model = copy.deepcopy(model)
    model.eval()
    if path == "fx":
        from torch.ao.quantization.quantize_fx import convert_fx

        converted = convert_fx(model)
    else:
        converted = torch.ao.quantization.convert(model, inplace=False)
    setattr(converted, _QAT_PATH_ATTR, path)
    setattr(converted, _QAT_BACKEND_ATTR, backend)
    _log(f"convert_qat: converted via {path} path to CPU INT8 ({backend})")
    return converted


def prepare_for_export(model: nn.Module) -> nn.Module:
    """Freeze an FX QAT-prepared model so the legacy ONNX exporter emits Q/DQ nodes.

    Disables observers (otherwise the exporter sees aten::copy from the running
    min/max update and fails) and freezes BN statistics. Returns a deep copy in eval
    mode. The fake-quant ops become QuantizeLinear / DequantizeLinear pairs.
    """
    if qat_path(model) is None:
        raise ValueError("prepare_for_export expects a model returned by prepare_qat")
    from torch.ao.quantization import disable_observer

    model = copy.deepcopy(model)
    model.eval()
    model.apply(disable_observer)
    try:
        from torch.ao.nn.intrinsic.qat import freeze_bn_stats

        model.apply(freeze_bn_stats)
    except Exception:  # noqa: BLE001
        pass
    return model


# ----------------------------------------------------------------------------------------
# C. Backend-independent fake quant (export-grade for TensorRT explicit INT8)
# ----------------------------------------------------------------------------------------


class _FakeQuantBase(nn.Module):
    """Shared state for the fake-quant wrappers.

    Buffers are 0-d tensors on purpose: the legacy ONNX exporter turns them into
    scalar initializers, which is what ONNX Runtime and TensorRT require for
    per-tensor QuantizeLinear scale / zero_point.
    """

    qmin = -128
    qmax = 127

    def __init__(self, per_channel_weights: bool):
        super().__init__()
        self.per_channel_weights = per_channel_weights
        self.register_buffer("act_scale", torch.tensor(1.0))
        self.register_buffer("act_zero_point", torch.tensor(0, dtype=torch.int32))
        self.register_buffer("act_min", torch.tensor(float("inf")))
        self.register_buffer("act_max", torch.tensor(float("-inf")))
        self.register_buffer("calibrated", torch.tensor(False))
        self.calibrating = False
        self.fake_quant_enabled = True

    def _observe(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            self.act_min = torch.minimum(self.act_min, x.min().detach())
            self.act_max = torch.maximum(self.act_max, x.max().detach())

    def freeze(self) -> None:
        """Turn observed activation range into an asymmetric int8 scale / zero point."""
        with torch.no_grad():
            # Every constant lives on the buffers' device so calibration also works on CUDA.
            zero = torch.zeros_like(self.act_min)
            lo = torch.minimum(self.act_min, zero)
            hi = torch.maximum(self.act_max, zero)
            if not torch.isfinite(lo) or not torch.isfinite(hi):
                lo, hi = zero - 1.0, zero + 1.0
            if os.environ.get("SEMDEFECT_SYMMETRIC_ACT", "0") == "1":
                # TensorRT explicit-precision INT8 requires zero_point == 0 (symmetric activations);
                # job 51645 used symmetric W8A8. Opt-in so the archived asymmetric CPU studies stay reproducible.
                amax = torch.maximum(-lo, hi)
                scale = torch.clamp(amax / float(self.qmax), min=1e-8)
                zp = torch.zeros_like(scale)
            else:
                scale = (hi - lo) / float(self.qmax - self.qmin)
                scale = torch.clamp(scale, min=1e-8)
                zp = torch.round(self.qmin - lo / scale).clamp(self.qmin, self.qmax)
            self.act_scale = scale.reshape(())
            self.act_zero_point = zp.to(torch.int32).reshape(())
            self.calibrated = torch.ones((), dtype=torch.bool, device=self.act_min.device)

    def _fq_act(self, x: torch.Tensor) -> torch.Tensor:
        if self.calibrating:
            self._observe(x)
            return x
        if not self.fake_quant_enabled:
            return x
        return torch.fake_quantize_per_tensor_affine(x, self.act_scale, self.act_zero_point, self.qmin, self.qmax)

    def _fq_weight(self, w: torch.Tensor) -> torch.Tensor:
        if not self.fake_quant_enabled:
            return w
        if self.per_channel_weights:
            amax = w.detach().abs().flatten(1).amax(dim=1).clamp(min=1e-8)
            scale = amax / float(self.qmax)
            zp = torch.zeros_like(scale, dtype=torch.int32)
            return torch.fake_quantize_per_channel_affine(w, scale, zp, 0, self.qmin, self.qmax)
        amax = w.detach().abs().max().clamp(min=1e-8)
        scale = (amax / float(self.qmax)).reshape(())
        zp = torch.zeros((), dtype=torch.int32, device=w.device)
        return torch.fake_quantize_per_tensor_affine(w, scale, zp, self.qmin, self.qmax)


class FakeQuantConv2d(_FakeQuantBase):
    def __init__(self, conv: nn.Conv2d, per_channel_weights: bool = True):
        super().__init__(per_channel_weights)
        self.conv = conv

    def forward(self, x):
        c = self.conv
        return F.conv2d(self._fq_act(x), self._fq_weight(c.weight), c.bias, c.stride, c.padding, c.dilation, c.groups)


class FakeQuantLinear(_FakeQuantBase):
    def __init__(self, linear: nn.Linear, per_channel_weights: bool = True):
        super().__init__(per_channel_weights)
        self.linear = linear

    def forward(self, x):
        return F.linear(self._fq_act(x), self._fq_weight(self.linear.weight), self.linear.bias)


def _wrap_children(model: nn.Module, per_channel_weights: bool) -> int:
    n = 0
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(model, name, FakeQuantConv2d(child, per_channel_weights))
            n += 1
        elif isinstance(child, nn.Linear):
            setattr(model, name, FakeQuantLinear(child, per_channel_weights))
            n += 1
        else:
            n += _wrap_children(child, per_channel_weights)
    return n


def insert_fake_quant(model: nn.Module, per_channel_weights: bool = True, inplace: bool = False) -> nn.Module:
    """Wrap every Conv2d and Linear in `model` with a fake-quant module.

    Works on any nn.Module without tracing, so EfficientNet's SiLU and depthwise
    convolutions are not a problem: they stay float ops between Q/DQ pairs, which is
    exactly how TensorRT handles them. Call `calibrate_fake_quant` afterwards to set
    activation ranges (until then activations use scale=1, zero_point=0, which is a
    valid but poor quantizer). Weights are quantized symmetrically from their current
    range on every forward (STE), so the model can be fine-tuned.
    """
    if not inplace:
        model = copy.deepcopy(model)
    n = _wrap_children(model, per_channel_weights)
    _log(f"insert_fake_quant: wrapped {n} Conv2d/Linear modules in {type(model).__name__}")
    return model


def fake_quant_modules(model: nn.Module) -> list[_FakeQuantBase]:
    return [m for m in model.modules() if isinstance(m, _FakeQuantBase)]


@torch.no_grad()
def calibrate_fake_quant(model: nn.Module, batches: Iterable, max_batches: int | None = 8) -> dict:
    """Run a few batches through a fake-quant model to set activation ranges.

    `batches` yields tensors or (tensor, label) pairs. Returns a stats dict with the
    number of batches / images seen and the number of fake-quant modules frozen.
    """
    mods = fake_quant_modules(model)
    if not mods:
        raise ValueError("model has no fake-quant modules; call insert_fake_quant first")
    was_training = model.training
    model.eval()
    for m in mods:
        m.calibrating = True
    n_batches = n_images = 0
    for batch in batches:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        model(x)
        n_batches += 1
        n_images += int(x.shape[0])
        if max_batches is not None and n_batches >= max_batches:
            break
    for m in mods:
        m.calibrating = False
        m.freeze()
    model.train(was_training)
    return {"n_calib_batches": n_batches, "n_calib_images": n_images, "n_fake_quant_modules": len(mods)}
