"""Uniform inference runners for the benchmark harness.

Every runner implements the same small interface so the harness can time them
identically:

    runner.name                       short backend id ("eager", "compile", "ort", "trt")
    runner.prepare(model_or_path, batch_size, img_size, device)
    runner.run(x) -> logits           x is a torch tensor [B,3,H,W] float32 on `device`
    runner.teardown()
    runner.provider / runner.precision / runner.notes / runner.model_size_mb

The harness never looks inside a runner. A runner that cannot be built must either
raise `NotAvailable` (hard dependency missing, for example TensorRT on a CPU box) or
record the failure in `runner.notes` and fall back to a working path (torch.compile).
"""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
from torch import nn


class NotAvailable(RuntimeError):
    """Raised when a backend's dependency (TensorRT, CUDA, an ORT provider) is missing."""


class ProviderMismatch(NotAvailable):
    """A GPU execution was requested but the active ORT provider is CPU (never a silent CPU row)."""


GPU_ORT_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider")


def check_gpu_provider(requested: Sequence[str], device_type: str, active: str, available: Sequence[str]) -> None:
    """Raise ProviderMismatch if a GPU run was asked for and ORT is not actually running on the GPU.

    A GPU run is asked for when the device is cuda or any requested provider is a CUDA / TensorRT EP.
    """
    want_gpu = device_type == "cuda" or any(p in GPU_ORT_PROVIDERS for p in requested)
    if not want_gpu:
        return
    missing = [p for p in requested if p in GPU_ORT_PROVIDERS and p not in available]
    if active not in GPU_ORT_PROVIDERS:
        raise ProviderMismatch(
            f"GPU execution requested (device={device_type}, providers={list(requested)}) but the active ORT "
            f"provider is {active!r}; not available in this onnxruntime build: {missing or 'none'} "
            f"(available: {list(available)}). Install onnxruntime-gpu or run with CPUExecutionProvider and "
            "--device cpu, labelled as CPU.")


def _file_size_mb(path: Optional[os.PathLike | str]) -> float:
    if path is None:
        return 0.0
    p = Path(path)
    if not p.exists():
        return 0.0
    return p.stat().st_size / (1024.0 * 1024.0)


def _state_dict_size_mb(model: nn.Module) -> float:
    """Size of the parameters and buffers in memory (a proxy for size on disk)."""
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        total += t.numel() * t.element_size()
    return total / (1024.0 * 1024.0)


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise NotAvailable("CUDA device requested but torch.cuda.is_available() is False")
    return dev


class Runner:
    """Base class. Subclasses set `name` and implement prepare / run / teardown."""

    name: str = "base"

    def __init__(self) -> None:
        self.provider: str = ""
        self.precision: str = "fp32"
        self.notes: list[str] = []
        self.model_size_mb: float = 0.0
        self.device: torch.device = torch.device("cpu")
        self.prepared: bool = False

    def prepare(self, model_or_path: Any, batch_size: int, img_size: int,
                device: str | torch.device | None = None) -> None:
        raise NotImplementedError

    def run(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def teardown(self) -> None:
        self.prepared = False

    def note(self, msg: str) -> None:
        if msg not in self.notes:
            self.notes.append(msg)

    def notes_str(self) -> str:
        return "; ".join(self.notes)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, provider={self.provider!r}, precision={self.precision!r})"


# --------------------------------------------------------------------------------------
# Torch eager
# --------------------------------------------------------------------------------------
class TorchEagerRunner(Runner):
    """Plain PyTorch eager inference.

    precision: "fp32" (default), "bf16" or "fp16". The reduced precisions use
    `torch.autocast` and are only honoured on CUDA; on CPU the runner records a note
    and runs fp32 (CPU bf16 autocast exists but is not what we want to measure).
    channels_last: convert the model and the inputs to NHWC memory format, which is
    what cuDNN / tensor cores prefer for convolutions.
    """

    name = "eager"

    def __init__(self, precision: str = "fp32", channels_last: bool = False, tf32: bool = False) -> None:
        super().__init__()
        if precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"unknown precision {precision!r}")
        self.requested_precision = precision
        self.precision = precision
        self.channels_last = channels_last
        # tf32=True means the harness enabled TF32 matmul/conv globally; an fp32 CUDA row is then
        # labelled "tf32" so it is never presented as strict FP32.
        self.tf32 = tf32
        self.model: Optional[nn.Module] = None
        self._autocast_dtype: Optional[torch.dtype] = None

    def _load(self, model_or_path: Any) -> nn.Module:
        if isinstance(model_or_path, nn.Module):
            return model_or_path
        path = Path(model_or_path)
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            self.model_size_mb = _file_size_mb(path)
            return obj
        raise TypeError(
            "A checkpoint path must contain a pickled nn.Module; for state_dict checkpoints "
            "build the model first (see semdefect.bench.harness.load_model) and pass the module."
        )

    def prepare(self, model_or_path: Any, batch_size: int, img_size: int,
                device: str | torch.device | None = None) -> None:
        self.device = _resolve_device(device)
        self.provider = "cuda" if self.device.type == "cuda" else "cpu"
        model = self._load(model_or_path).eval().to(self.device)
        if self.model_size_mb == 0.0:
            self.model_size_mb = _state_dict_size_mb(model)
        if self.channels_last:
            model = model.to(memory_format=torch.channels_last)
        self.model = model
        self._autocast_dtype = None
        self.precision = self.requested_precision
        if self.requested_precision == "fp32" and self.tf32 and self.device.type == "cuda":
            self.precision = "tf32"
        if self.requested_precision in ("bf16", "fp16"):
            if self.device.type == "cuda":
                self._autocast_dtype = torch.bfloat16 if self.requested_precision == "bf16" else torch.float16
                self.precision = self.requested_precision
            else:
                self.precision = "fp32"
                self.note(f"{self.requested_precision} autocast requested but device is CPU; ran fp32")
        self.prepared = True

    def _maybe_channels_last(self, x: torch.Tensor) -> torch.Tensor:
        if self.channels_last and x.dim() == 4:
            return x.contiguous(memory_format=torch.channels_last)
        return x

    @torch.inference_mode()
    def run(self, x: torch.Tensor) -> torch.Tensor:
        assert self.model is not None, "call prepare() first"
        x = self._maybe_channels_last(x.to(self.device, non_blocking=True))
        if self._autocast_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=self._autocast_dtype):
                out = self.model(x)
            return out.float()
        return self.model(x)

    def teardown(self) -> None:
        self.model = None
        super().teardown()


# --------------------------------------------------------------------------------------
# torch.compile
# --------------------------------------------------------------------------------------
class TorchCompileRunner(TorchEagerRunner):
    """`torch.compile` on top of the eager runner.

    mode: one of torch.compile's modes ("default", "reduce-overhead", "max-autotune",
    "max-autotune-no-cudagraphs"). Compilation happens lazily on the first forward call,
    so `prepare` triggers one forward on a dummy batch to pay the compile cost before the
    harness starts its warmup. Any failure during compilation or the first call is caught:
    the runner then falls back to the eager module, sets `compile_ok = False` and records
    the exception type in `notes`, so a bench row is still produced and the failure is
    visible in the CSV instead of crashing the whole sweep.
    """

    name = "compile"

    def __init__(self, mode: str = "default", precision: str = "fp32", channels_last: bool = False,
                 dynamic: Optional[bool] = False, backend: str = "inductor", tf32: bool = False) -> None:
        super().__init__(precision=precision, channels_last=channels_last, tf32=tf32)
        self.mode = mode
        self.dynamic = dynamic
        self.backend = backend
        self.compile_ok: bool = False
        self.compile_time_s: float = 0.0
        self._compiled: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    def prepare(self, model_or_path: Any, batch_size: int, img_size: int,
                device: str | torch.device | None = None) -> None:
        super().prepare(model_or_path, batch_size, img_size, device)
        assert self.model is not None
        self.provider = f"{self.provider}/{self.backend}:{self.mode}"
        t0 = time.perf_counter()
        try:
            if not hasattr(torch, "compile"):
                raise NotAvailable("torch.compile is not available in this torch build")
            compiled = torch.compile(self.model, mode=self.mode, dynamic=self.dynamic, backend=self.backend)
            dummy = torch.randn(batch_size, 3, img_size, img_size, device=self.device)
            dummy = self._maybe_channels_last(dummy)
            with torch.inference_mode():
                if self._autocast_dtype is not None:
                    with torch.autocast(device_type="cuda", dtype=self._autocast_dtype):
                        compiled(dummy)
                else:
                    compiled(dummy)
            self._compiled = compiled
            self.compile_ok = True
        except Exception as exc:  # noqa: BLE001 - we want every failure reported, not raised
            self._compiled = None
            self.compile_ok = False
            msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            self.note(f"torch.compile failed ({type(exc).__name__}: {msg[:120]}); fell back to eager")
            with contextlib.suppress(Exception):
                torch._dynamo.reset()
        self.compile_time_s = time.perf_counter() - t0
        self.note(f"compile_time_s={self.compile_time_s:.2f}")

    @torch.inference_mode()
    def run(self, x: torch.Tensor) -> torch.Tensor:
        if self._compiled is None:
            return super().run(x)
        x = self._maybe_channels_last(x.to(self.device, non_blocking=True))
        if self._autocast_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=self._autocast_dtype):
                out = self._compiled(x)
            return out.float()
        return self._compiled(x)

    def teardown(self) -> None:
        self._compiled = None
        with contextlib.suppress(Exception):
            torch._dynamo.reset()
        super().teardown()


# --------------------------------------------------------------------------------------
# ONNX Runtime
# --------------------------------------------------------------------------------------
class OnnxRuntimeRunner(Runner):
    """ONNX Runtime inference from an exported .onnx file.

    providers: ordered preference list, for example
      ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"].
    ORT silently drops providers that are not compiled in, so after the session is
    created the runner reads `session.get_providers()[0]` and records it as
    `provider`; the CSV therefore shows what actually ran, not what was asked for.
    FAIL CLOSED: if the device is cuda or a CUDA / TensorRT EP is requested and the active
    provider is not a GPU provider, `prepare` raises `ProviderMismatch` (no silent CPU rows).
    intra_op_threads: CPU thread count (the laptop protocol uses 4).
    precision: a label only ("fp32", "fp16", "int8"); the ONNX graph decides the math.
    tf32: None leaves the CUDA EP default; True / False sets its `use_tf32` option explicitly.
    """

    name = "ort"

    def __init__(self, providers: Optional[Sequence[str]] = None, intra_op_threads: Optional[int] = None,
                 precision: str = "fp32", provider_options: Optional[list[dict]] = None,
                 tf32: Optional[bool] = None) -> None:
        super().__init__()
        self.requested_providers = list(providers) if providers else None
        self.intra_op_threads = intra_op_threads
        self.precision = precision
        self.tf32 = tf32
        self.provider_options = provider_options
        self.session = None
        self.input_name: str = ""
        self.output_name: str = ""
        self._io_binding_ok = False

    def prepare(self, model_or_path: Any, batch_size: int, img_size: int,
                device: str | torch.device | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise NotAvailable("onnxruntime is not installed") from exc
        path = Path(model_or_path)
        if not path.exists():
            raise FileNotFoundError(path)
        self.model_size_mb = _file_size_mb(path)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        avail = ort.get_available_providers()
        providers = self.requested_providers or (
            ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device.type == "cuda" else ["CPUExecutionProvider"]
        )
        requested = list(providers)
        missing = [p for p in providers if p not in avail]
        if missing:
            self.note(f"providers not available in this ORT build: {','.join(missing)}")
        providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        if self.intra_op_threads:
            so.intra_op_num_threads = int(self.intra_op_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        kwargs: dict[str, Any] = {"providers": providers}
        if self.provider_options:
            kwargs["provider_options"] = self.provider_options
        elif self.tf32 is not None and "CUDAExecutionProvider" in providers:
            kwargs["provider_options"] = [{"use_tf32": "1" if self.tf32 else "0"} if p == "CUDAExecutionProvider"
                                          else {} for p in providers]
            self.note(f"ort cuda use_tf32={int(bool(self.tf32))}")
        self.session = ort.InferenceSession(str(path), sess_options=so, **kwargs)
        self.provider = self.session.get_providers()[0]
        check_gpu_provider(requested, self.device.type, self.provider, avail)
        if self.tf32 and self.precision == "fp32" and self.provider == "CUDAExecutionProvider":
            self.precision = "tf32"
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        if self.intra_op_threads:
            self.note(f"intra_op_threads={self.intra_op_threads}")
        # Only feed CUDA tensors straight to ORT when a CUDA-side provider actually runs.
        self._io_binding_ok = self.provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider") \
            and self.device.type == "cuda"
        self.prepared = True

    def run(self, x: torch.Tensor) -> torch.Tensor:
        assert self.session is not None, "call prepare() first"
        if self._io_binding_ok:
            # Zero-copy path: bind the torch CUDA tensor's data pointer to the ORT input.
            x = x.contiguous()
            io = self.session.io_binding()
            io.bind_input(self.input_name, device_type="cuda", device_id=x.device.index or 0,
                          element_type=np.float32, shape=tuple(x.shape), buffer_ptr=x.data_ptr())
            io.bind_output(self.output_name, device_type="cuda", device_id=x.device.index or 0)
            self.session.run_with_iobinding(io)
            out = io.copy_outputs_to_cpu()[0]
            return torch.from_numpy(np.ascontiguousarray(out)).to(x.device)
        arr = x.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        out = self.session.run([self.output_name], {self.input_name: arr})[0]
        return torch.from_numpy(np.ascontiguousarray(out))

    def teardown(self) -> None:
        self.session = None
        super().teardown()


# --------------------------------------------------------------------------------------
# TensorRT (native engine)
# --------------------------------------------------------------------------------------
class TensorRTRunner(Runner):
    """Run a serialized TensorRT engine (`.engine`, the repo convention) through the TensorRT Python API.

    STATUS: UNTESTED ON THIS MACHINE. The development box has no CUDA and no `tensorrt`
    package, so only the import-failure path (`NotAvailable`) is covered by tests. The
    execution path follows the TensorRT 8.6 / 10.x `IExecutionContext.execute_async_v3`
    pattern with `set_tensor_address`, using torch CUDA tensors as the device buffers so
    no pycuda is needed. It must be validated on the A100 node before any number from
    it is reported (run `run_parity` against the eager runner first).

    Precision is reported from the engine builder flags when the engine metadata is
    not available; pass `precision="fp16"` or `"int8"` explicitly to label the row.
    """

    name = "trt"

    def __init__(self, precision: str = "fp16") -> None:
        super().__init__()
        self.precision = precision
        self.engine = None
        self.context = None
        self.input_name: str = ""
        self.output_name: str = ""
        self._out: Optional[torch.Tensor] = None
        self._stream: Optional[torch.cuda.Stream] = None
        self._uses_v3 = True

    def prepare(self, model_or_path: Any, batch_size: int, img_size: int,
                device: str | torch.device | None = None) -> None:
        try:
            import tensorrt as trt  # noqa: F401
        except ImportError as exc:
            raise NotAvailable("tensorrt python package is not installed on this machine") from exc
        if not torch.cuda.is_available():
            raise NotAvailable("TensorRT runner needs a CUDA device")
        path = Path(model_or_path)
        if not path.exists():
            raise FileNotFoundError(path)
        self.model_size_mb = _file_size_mb(path)
        self.device = _resolve_device(device or "cuda")
        self.provider = f"tensorrt-{trt.__version__}"
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine {path}")
        self.context = self.engine.create_execution_context()
        # TensorRT 8.5+ exposes named tensors; older builds use binding indices.
        if hasattr(self.engine, "num_io_tensors"):
            names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
            outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
            self._uses_v3 = True
        else:  # pragma: no cover - legacy API
            names = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)]
            inputs = [n for n in names if self.engine.binding_is_input(n)]
            outputs = [n for n in names if not self.engine.binding_is_input(n)]
            self._uses_v3 = False
        self.input_name, self.output_name = inputs[0], outputs[0]
        shape = (batch_size, 3, img_size, img_size)
        if self._uses_v3:
            lo, _, hi = self.engine.get_tensor_profile_shape(self.input_name, 0)
            if not all(int(a) <= b <= int(c) for a, b, c in zip(lo, shape, hi)):
                raise ValueError(f"input shape {shape} outside engine profile [{tuple(lo)}, {tuple(hi)}] of {path}; "
                                 "use the _b64 engine for batch > 1 and the _b1 engine for batch 1")
            if self.context.set_input_shape(self.input_name, shape) is False:
                raise RuntimeError(f"set_input_shape{shape} rejected by the engine {path}")
            out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        else:  # pragma: no cover
            self.context.set_binding_shape(self.engine.get_binding_index(self.input_name), shape)
            out_shape = tuple(self.context.get_binding_shape(self.engine.get_binding_index(self.output_name)))
        self._out = torch.empty(out_shape, dtype=torch.float32, device=self.device)
        self._stream = torch.cuda.Stream(device=self.device)
        self.note("TensorRTRunner execution path untested on the dev box; validate with run_parity on A100")
        self.prepared = True

    def run(self, x: torch.Tensor) -> torch.Tensor:
        assert self.context is not None and self._out is not None, "call prepare() first"
        x = x.to(self.device).contiguous().float()
        if self._uses_v3:
            self.context.set_tensor_address(self.input_name, x.data_ptr())
            self.context.set_tensor_address(self.output_name, self._out.data_ptr())
            ok = self.context.execute_async_v3(stream_handle=self._stream.cuda_stream)
        else:  # pragma: no cover
            ok = self.context.execute_async_v2(bindings=[x.data_ptr(), self._out.data_ptr()],
                                               stream_handle=self._stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute failed")
        self._stream.synchronize()
        return self._out.clone()

    def teardown(self) -> None:
        self.context = None
        self.engine = None
        self._out = None
        super().teardown()


BACKENDS: dict[str, type[Runner]] = {
    "eager": TorchEagerRunner,
    "compile": TorchCompileRunner,
    "ort": OnnxRuntimeRunner,
    "trt": TensorRTRunner,
}


def make_runner(backend: str, **kwargs: Any) -> Runner:
    """Factory used by the CLI: `make_runner("ort", providers=[...])`."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[backend](**kwargs)


__all__ = [
    "NotAvailable", "ProviderMismatch", "check_gpu_provider", "GPU_ORT_PROVIDERS", "Runner", "TorchEagerRunner", "TorchCompileRunner", "OnnxRuntimeRunner",
    "TensorRTRunner", "BACKENDS", "make_runner",
]
