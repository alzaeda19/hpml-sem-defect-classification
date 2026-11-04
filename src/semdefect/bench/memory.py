"""Memory measurement with an explicit scope recorded on every bench row (`memory_scope` column).

Scopes:
  "torch_allocator"   torch.cuda.max_memory_allocated() after reset_peak_memory_stats() per batch
                      size. Sees ONLY the PyTorch caching allocator: ONNX Runtime arenas and TensorRT
                      engine / activation memory are invisible to it, so ORT and TRT rows under this
                      scope measure only the torch-side input/output tensors.
  "nvml_process"      NVML per-process GPU memory (pynvml), sampled after every timed iteration
                      (outside the timed bracket), minus a baseline sampled once before the first
                      model load and after CUDA context creation. Sees torch, ORT and TensorRT
                      allocations alike, plus library workspaces (cuDNN, cuBLAS) created after the
                      baseline. Fails closed if NVML does not report this process.
  "not_measured_cpu"  CPU runs: peak_mem_mb is NaN.

The 4x memory target may only be judged on ONE declared scope applied to every row of the
comparison (docs/BENCH_PROTOCOL.md section 1). bench_all.sbatch declares nvml_process.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

SCOPES = ("auto", "torch_allocator", "nvml_process", "not_measured_cpu")


class MemoryScopeError(RuntimeError):
    """The requested memory scope cannot be honoured (fail closed, never a silent 0)."""


class NotMeasuredCPU:
    scope = "not_measured_cpu"

    def begin(self) -> None:
        pass

    def sample(self) -> None:
        pass

    def peak_mb(self) -> float:
        return float("nan")


class TorchAllocator:
    scope = "torch_allocator"

    def __init__(self, device: torch.device):
        self.device = device

    def begin(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

    def sample(self) -> None:
        pass

    def peak_mb(self) -> float:
        return torch.cuda.max_memory_allocated(self.device) / 2**20


def _nvml_process_used_bytes(nvml, handle, pid: int) -> Optional[int]:
    getters = [getattr(nvml, n) for n in ("nvmlDeviceGetComputeRunningProcesses_v3",
                                          "nvmlDeviceGetComputeRunningProcesses_v2",
                                          "nvmlDeviceGetComputeRunningProcesses") if hasattr(nvml, n)]
    for get in getters:
        try:
            procs = get(handle)
        except Exception:  # noqa: BLE001 - try the next API version
            continue
        for p in procs:
            if int(p.pid) == pid:
                used = getattr(p, "usedGpuMemory", None)
                return None if used is None else int(used)
        # The CUDA context exists before the baseline, so a missing pid means NVML cannot see this
        # process (PID namespace, permissions): fail closed rather than report 0.
        return None
    return None


class NvmlProcess:
    """Peak NVML process memory minus a pre-load baseline. `nvml` is injectable for tests."""

    scope = "nvml_process"

    def __init__(self, device_index: int = 0, nvml=None, pid: Optional[int] = None):
        if nvml is None:
            try:
                import pynvml as nvml  # type: ignore
            except ImportError as exc:
                raise MemoryScopeError("memory scope nvml_process needs pynvml (pip install nvidia-ml-py)") from exc
        self.nvml = nvml
        self.pid = os.getpid() if pid is None else pid
        nvml.nvmlInit()
        self.handle = nvml.nvmlDeviceGetHandleByIndex(int(device_index))
        self.baseline_bytes = self._read()
        self._samples: list[int] = []

    def _read(self) -> int:
        used = _nvml_process_used_bytes(self.nvml, self.handle, self.pid)
        if used is None:
            raise MemoryScopeError(f"NVML does not report per-process memory for pid {self.pid} "
                                   "(container PID namespace, MIG, or permissions); use torch_allocator "
                                   "for every row instead and say so")
        return used

    def begin(self) -> None:
        self._samples = []

    def sample(self) -> None:
        self._samples.append(self._read())

    def peak_mb(self) -> float:
        if not self._samples:
            return float("nan")
        return max(0, max(self._samples) - self.baseline_bytes) / 2**20


def make_memory_meter(scope: str, device: torch.device):
    """Build the meter for `scope` ("auto" picks nvml_process if pynvml imports, else torch_allocator)."""
    if scope not in SCOPES:
        raise ValueError(f"memory scope must be one of {SCOPES}")
    if device.type != "cuda":
        if scope in ("torch_allocator", "nvml_process"):
            raise MemoryScopeError(f"memory scope {scope!r} requested on a {device.type} device")
        return NotMeasuredCPU()
    if scope == "not_measured_cpu":
        raise MemoryScopeError("not_measured_cpu is only valid on CPU")
    # Create the CUDA context first so the NVML baseline excludes it.
    torch.zeros(1, device=device)
    torch.cuda.synchronize(device)
    if scope == "torch_allocator":
        return TorchAllocator(device)
    if scope == "auto":
        try:
            import pynvml  # noqa: F401
        except ImportError:
            return TorchAllocator(device)
    return NvmlProcess(device.index or 0)


def is_nan(v: float) -> bool:
    return isinstance(v, float) and math.isnan(v)
