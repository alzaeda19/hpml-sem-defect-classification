"""Benchmark harness, backends and roofline analysis (workstream 5).

    from semdefect.bench import run_benchmark, run_parity, BenchResult, backends
    runner = backends.TorchEagerRunner()
    rows = run_benchmark(runner, model, batch_sizes=(1, 8, 64), out_dir="results/student_eager")

Harness names are resolved lazily so that `python -m semdefect.bench.harness` does not
import the module twice (runpy warns when a package __init__ already imported it).
"""
from __future__ import annotations

from . import backends, memory, roofline
from .backends import NotAvailable, ProviderMismatch, make_runner
from .memory import MemoryScopeError

_HARNESS_NAMES = {"BENCH_COLUMNS", "BenchResult", "ParityResult", "run_benchmark", "run_parity",
                  "load_parity_images", "parity_report", "load_model", "harness"}

__all__ = [
    "backends", "memory", "roofline", "NotAvailable", "ProviderMismatch", "MemoryScopeError", "make_runner",
    "BENCH_COLUMNS", "BenchResult", "ParityResult", "run_benchmark", "run_parity", "load_parity_images",
    "parity_report", "load_model",
]


def __getattr__(name: str):
    if name in _HARNESS_NAMES:
        import importlib

        harness = importlib.import_module(f"{__name__}.harness")
        return harness if name == "harness" else getattr(harness, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
