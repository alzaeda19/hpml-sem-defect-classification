"""Benchmark harness: time any Runner over a batch-size sweep and write bench.csv.

Protocol (full text in docs/BENCH_PROTOCOL.md):

* one fixed random input per batch size, generated from `seed` (timing only; accuracy and parity
  use real images);
* `warmup` untimed forward passes, then `iters` timed passes;
* on CUDA, `torch.cuda.synchronize()` before and after every timed call so the wall
  clock covers the whole kernel sequence; on CPU `time.perf_counter()` brackets the call;
* latency percentiles: `np.percentile(lat, 50 / 90 / 99)` (linear interpolation);
* memory: one declared scope per run, written to the `memory_scope` column of every row
  ("nvml_process", "torch_allocator" or "not_measured_cpu", see semdefect.bench.memory);
* `images_per_sec = batch_size / (p50 latency in seconds)`;
* numerics: cudnn.benchmark on by default (`--cudnn-benchmark on|off`; `off` isolates the cuDNN
  autotune workspace from the memory figure), cudnn.deterministic=False, TF32 explicitly on or off
  (`--tf32`, default off); all flags are recorded in bench_meta.json and provenance.json.

Fail closed: a missing --ckpt / --onnx / --engine file exits 2 before anything runs; a
missing backend dependency, a GPU request that ends up on the CPU provider, a checkpoint that
does not match the model, or an unavailable memory scope exits 2; a run in which every batch
size failed exits 3.

CLI:
    python -m semdefect.bench.harness --backend eager --model-name efficientnet_b0 \
        --ckpt results/distill_effb0/best.pt --batch-sizes 1,8,64 --img-size 224 --run-name student_eager
    python -m semdefect.bench.harness --backend ort --onnx results/export_effb0/student_fp32.onnx \
        --providers CUDAExecutionProvider --device cuda
    python -m semdefect.bench.harness --backend trt --engine results/export_effb0/student_fp16_b64.engine
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np
import torch

from semdefect.common import paths as _paths
from semdefect.common.checkpoint import CheckpointError, load_state_strict, read_checkpoint, sha256_file

from .backends import (
    BACKENDS,
    NotAvailable,
    OnnxRuntimeRunner,
    Runner,
    TensorRTRunner,
    TorchCompileRunner,
    TorchEagerRunner,
    make_runner,  # noqa: F401 - re-exported
)
from .memory import SCOPES, MemoryScopeError, make_memory_meter

# Column order is a shared contract (docs/BENCH_PROTOCOL.md). Do not reorder.
BENCH_COLUMNS = [
    "backend", "provider", "precision", "batch_size", "img_size", "warmup", "iters",
    "latency_p50_ms", "latency_p90_ms", "latency_p99_ms", "images_per_sec",
    "peak_mem_mb", "memory_scope", "model_size_mb", "device", "notes",
]

DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)

# Errors that mean the run itself is misconfigured: re-raised instead of becoming FAILED rows.
FATAL_ERRORS = (NotAvailable, MemoryScopeError, CheckpointError, FileNotFoundError)

EXIT_BAD_INPUT = 2
EXIT_ALL_FAILED = 3


@dataclass
class BenchResult:
    """One row of bench.csv plus the raw per-call latencies (not written to the CSV)."""

    backend: str
    provider: str
    precision: str
    batch_size: int
    img_size: int
    warmup: int
    iters: int
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p99_ms: float
    images_per_sec: float
    peak_mem_mb: float
    model_size_mb: float
    device: str
    memory_scope: str = "not_measured_cpu"
    notes: str = ""
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return math.isnan(self.latency_p50_ms)

    def as_row(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("latencies_ms")
        return {k: d[k] for k in BENCH_COLUMNS}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


# --------------------------------------------------------------------------------------
# Numerics flags
# --------------------------------------------------------------------------------------
def apply_numerics(tf32: bool, cudnn_benchmark: bool = True) -> dict[str, Any]:
    """Set the benchmark numerics flags explicitly and return what is actually in effect.

    Benchmarks never use deterministic cuDNN. cudnn.benchmark is on by default: cuDNN autotunes during
    warmup, which is what a deployment would do. `--cudnn-benchmark off` disables autotuning so the
    peak-memory figure excludes autotune workspaces (memory isolation run). TF32 is a stated choice,
    never a default.
    """
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    return read_numerics(tf32_requested=tf32)


def read_numerics(tf32_requested: Optional[bool] = None) -> dict[str, Any]:
    return {
        "tf32_requested": tf32_requested,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "torch_num_threads": torch.get_num_threads(),
    }


def collect_meta(extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Environment metadata written next to bench.csv as bench_meta.json."""
    meta: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_count": 0,
        "driver_version": None,
        "cpu_model": _cpu_model(),
        "cpu_count": __import__("os").cpu_count(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "numerics": read_numerics(),
    }
    if torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(0)
        meta["gpu_count"] = torch.cuda.device_count()
        props = torch.cuda.get_device_properties(0)
        meta["gpu_total_mem_gb"] = round(props.total_memory / 1e9, 2)
        meta["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=5)
            meta["driver_version"] = out.stdout.strip().splitlines()[0] if out.returncode == 0 else None
        except Exception:
            meta["driver_version"] = None
    try:
        import onnxruntime as ort

        meta["onnxruntime_version"] = ort.__version__
        meta["onnxruntime_providers"] = ort.get_available_providers()
    except Exception:
        pass
    try:
        import tensorrt as trt

        meta["tensorrt_version"] = trt.__version__
    except Exception:
        meta["tensorrt_version"] = None
    if extra:
        meta.update(extra)
    return meta


def time_runner(runner: Runner, x: torch.Tensor, warmup: int, iters: int, device: torch.device,
                after_iter: Optional[Callable[[], None]] = None) -> list[float]:
    """Return per-call latencies in ms. `after_iter` (memory sampling) runs OUTSIDE the timed bracket."""
    for _ in range(warmup):
        runner.run(x)
    _sync(device)
    lat: list[float] = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        runner.run(x)
        _sync(device)
        lat.append((time.perf_counter() - t0) * 1000.0)
        if after_iter is not None:
            after_iter()
    return lat


def summarize(lat_ms: Sequence[float], batch_size: int) -> dict[str, float]:
    a = np.asarray(lat_ms, dtype=np.float64)
    p50, p90, p99 = (float(np.percentile(a, q)) for q in (50, 90, 99))
    ips = batch_size / (p50 / 1000.0) if p50 > 0 else 0.0
    return {"latency_p50_ms": p50, "latency_p90_ms": p90, "latency_p99_ms": p99, "images_per_sec": ips}


def write_bench_csv(rows: Iterable[BenchResult], path: Path, append: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and append
    if exists:
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
        if header != BENCH_COLUMNS:
            raise ValueError(f"cannot append to {path}: its header {header} != BENCH_COLUMNS {BENCH_COLUMNS}")
    with open(path, "a" if append else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BENCH_COLUMNS)
        if not exists:
            w.writeheader()
        for r in rows:
            row = r.as_row()
            for k in ("latency_p50_ms", "latency_p90_ms", "latency_p99_ms", "images_per_sec", "peak_mem_mb", "model_size_mb"):
                row[k] = f"{row[k]:.4f}"
            w.writerow(row)
    return path


def run_benchmark(
    runner: Runner,
    model_or_path: Any,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    img_size: int = 224,
    warmup: int = 20,
    iters: int = 100,
    device: str | torch.device | None = None,
    seed: int = 0,
    out_dir: Optional[str | Path] = None,
    model_path_for_size: Optional[str | Path] = None,
    append: bool = False,
    extra_notes: str = "",
    meta_extra: Optional[dict[str, Any]] = None,
    memory_scope: str = "auto",
    memory_meter: Any = None,
) -> list[BenchResult]:
    """Benchmark `runner` on `model_or_path` across `batch_sizes`.

    Returns one BenchResult per batch size. If `out_dir` is given, writes
    `<out_dir>/bench.csv` (columns = BENCH_COLUMNS), `bench_meta.json` and `bench_latencies.json`.
    `runner.prepare` is called once per batch size (TensorRT engines and torch.compile graphs are
    shape-specialised). A per-batch failure (for example OOM at 64) is recorded as a row with NaN
    latencies and `FAILED <Error>` in notes; configuration errors (FATAL_ERRORS: missing dependency,
    GPU provider not active, missing file, checkpoint mismatch, unavailable memory scope) are raised.
    `memory_meter` overrides `memory_scope` (test hook; must provide scope/begin/sample/peak_mb).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    # Created BEFORE the first prepare, so an NVML baseline excludes every model / engine load.
    meter = memory_meter if memory_meter is not None else make_memory_meter(memory_scope, dev)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    results: list[BenchResult] = []
    for bs in batch_sizes:
        bs = int(bs)
        x = torch.randn(bs, 3, img_size, img_size, generator=gen, dtype=torch.float32).to(dev)
        notes: list[str] = []
        if extra_notes:
            notes.append(extra_notes)
        if meter.scope == "torch_allocator" and runner.name in ("ort", "trt"):
            notes.append("memory_scope torch_allocator excludes ORT/TensorRT allocations")
        meter.begin()
        try:
            runner.prepare(model_or_path, bs, img_size, dev)
            lat = time_runner(runner, x, warmup, iters, dev, after_iter=meter.sample)
            stats = summarize(lat, bs)
            peak_mb = meter.peak_mb()
        except FATAL_ERRORS:
            runner.teardown()
            raise
        except Exception as exc:  # noqa: BLE001
            lat = []
            stats = {k: float("nan") for k in ("latency_p50_ms", "latency_p90_ms", "latency_p99_ms", "images_per_sec")}
            peak_mb = float("nan")
            msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            notes.append(f"FAILED {type(exc).__name__}: {msg[:160]}")
        size_mb = runner.model_size_mb
        if model_path_for_size is not None and Path(model_path_for_size).exists():
            size_mb = Path(model_path_for_size).stat().st_size / (1024.0 * 1024.0)
        if runner.notes:
            notes.extend(runner.notes)
        results.append(BenchResult(
            backend=runner.name, provider=runner.provider, precision=runner.precision,
            batch_size=bs, img_size=img_size, warmup=warmup, iters=iters,
            peak_mem_mb=peak_mb, memory_scope=meter.scope, model_size_mb=size_mb, device=str(dev),
            notes="; ".join(dict.fromkeys(notes)), latencies_ms=lat, **stats,
        ))
        runner.teardown()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_bench_csv(results, out_dir / "bench.csv", append=append)
        meta = collect_meta(meta_extra)
        meta.update({"runner": repr(runner), "img_size": img_size, "warmup": warmup, "iters": iters, "seed": seed,
                     "batch_sizes": [int(b) for b in batch_sizes], "memory_scope": meter.scope,
                     "n_failed_rows": sum(r.failed for r in results)})
        if hasattr(meter, "baseline_bytes"):
            meta["nvml_baseline_mb"] = meter.baseline_bytes / 2**20
        with open(out_dir / "bench_meta.json", "w") as f:
            json.dump(meta, f, indent=2, default=str)
        with open(out_dir / "bench_latencies.json", "w") as f:
            json.dump({str(r.batch_size): r.latencies_ms for r in results}, f)
    return results


# --------------------------------------------------------------------------------------
# Accuracy parity
# --------------------------------------------------------------------------------------
@dataclass
class ParityResult:
    n_images: int
    max_abs_logit_diff: float
    mean_abs_logit_diff: float
    top1_agreement: float
    passed: bool
    atol: float
    rel_diff: float = float("nan")          # max_abs_logit_diff / max |reference logit|
    max_abs_ref_logit: float = float("nan")
    min_top1_agreement: float = 1.0
    input_kind: str = "unspecified"         # "real_images" (primary) or "noise_N01" (secondary diagnostic)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iter_batches(loader_or_tensor: Any, batch_size: int) -> Iterable[torch.Tensor]:
    if isinstance(loader_or_tensor, torch.Tensor):
        for i in range(0, loader_or_tensor.shape[0], batch_size):
            yield loader_or_tensor[i:i + batch_size]
        return
    for item in loader_or_tensor:
        x = item[0] if isinstance(item, (tuple, list)) else item
        yield x


def run_parity(
    reference_runner: Runner,
    candidate_runner: Runner,
    loader_or_tensor: Any,
    atol: float = 1e-3,
    min_top1_agreement: float = 1.0,
    batch_size: int = 8,
    input_kind: str = "unspecified",
) -> ParityResult:
    """Compare two prepared runners on the same inputs.

    Reports max / mean absolute logit difference, the relative difference
    (max abs diff / max |reference logit|) and the top-1 agreement rate. `passed` is True when
    `max_abs_logit_diff <= atol` AND agreement >= `min_top1_agreement`. The primary parity input is
    real dataset images (`load_parity_images`); N(0,1) noise is a secondary diagnostic only.
    """
    max_diff = 0.0
    sum_diff = 0.0
    max_ref = 0.0
    n = 0
    n_classes = 1
    agree = 0
    for x in _iter_batches(loader_or_tensor, batch_size):
        ref = reference_runner.run(x).detach().float().cpu()
        cand = candidate_runner.run(x).detach().float().cpu()
        if ref.shape != cand.shape:
            raise ValueError(f"logit shape mismatch: reference {tuple(ref.shape)} vs candidate {tuple(cand.shape)}")
        diff = (ref - cand).abs()
        max_diff = max(max_diff, float(diff.max()))
        max_ref = max(max_ref, float(ref.abs().max()))
        sum_diff += float(diff.sum())
        n_classes = ref.shape[1]
        agree += int((ref.argmax(1) == cand.argmax(1)).sum())
        n += int(x.shape[0])
    mean_diff = sum_diff / max(1, n * n_classes)
    top1 = agree / n if n else 0.0
    return ParityResult(
        n_images=n, max_abs_logit_diff=max_diff, mean_abs_logit_diff=mean_diff,
        top1_agreement=top1, passed=bool(n and max_diff <= atol and top1 >= min_top1_agreement), atol=atol,
        rel_diff=max_diff / max(max_ref, 1e-12), max_abs_ref_logit=max_ref,
        min_top1_agreement=min_top1_agreement, input_kind=input_kind,
    )


def load_parity_images(csv_path: str | Path, root: str | Path, split_file: str | Path, split: str = "val",
                       n: int = 64, img_size: int = 224, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """Real dataset images for parity: a seeded subset of `split`, eval transform, [n,3,H,W]."""
    from semdefect.data import CarinthiaDataset, build_transforms

    ds = CarinthiaDataset(csv_path, root, split_file=split_file, split=split,
                          transform=build_transforms(img_size, train=False))
    if len(ds) == 0:
        raise ValueError(f"split {split!r} of {split_file} is empty")
    k = min(int(n), len(ds))
    idx = sorted(np.random.default_rng(int(seed)).choice(len(ds), size=k, replace=False).tolist())
    x = torch.stack([ds[i][0] for i in idx])
    info = {"csv": str(csv_path), "root": str(root), "split_file": str(split_file),
            "split_sha256": sha256_file(split_file), "split": split, "n_images": k, "img_size": img_size,
            "seed": seed, "file_names": [ds.file_names[i] for i in idx]}
    return x, info


def parity_report(reference: Runner, candidate: Runner, real_x: Optional[torch.Tensor], real_info: Optional[dict],
                  noise_x: Optional[torch.Tensor], atol: float, min_top1: float, batch_size: int) -> dict:
    """parity.json content: real-image parity is primary; noise parity is a labelled secondary diagnostic."""
    out: dict[str, Any] = {"reference": repr(reference), "candidate": repr(candidate)}
    if real_x is not None:
        out["primary"] = run_parity(reference, candidate, real_x, atol, min_top1, batch_size, "real_images").as_dict()
        out["primary_input"] = {k: v for k, v in (real_info or {}).items() if k != "file_names"}
        out["primary_file_names"] = (real_info or {}).get("file_names", [])
        out["admissibility_basis"] = "primary (real images)"
    else:
        out["primary"] = None
        out["admissibility_basis"] = "NONE: real-image parity not run (--parity-noise-only); row not admissible"
    if noise_x is not None:
        out["secondary_noise_diagnostic"] = run_parity(reference, candidate, noise_x, atol, min_top1, batch_size,
                                                       "noise_N01").as_dict()
        out["secondary_note"] = ("N(0,1) input is far outside the training distribution of a BatchNorm network; "
                                 "use only to catch broken exports, never for admissibility")
    return out


# --------------------------------------------------------------------------------------
# Model loading for the CLI (fail closed)
# --------------------------------------------------------------------------------------
def load_model(model_name: str, ckpt: Optional[str], num_classes: int = 6, kind: str = "auto",
               img_size: int = 224, allow_random_weights: bool = False) -> torch.nn.Module:
    """Build a model with pretrained=False and load `ckpt` strictly (semdefect.common.checkpoint).

    Teacher names ("dinov2*" or kind="teacher") go through `semdefect.teacher.build_teacher`,
    everything else through `semdefect.distill.build_student`; there is no timm fallback. A
    checkpoint with key "qat_state_dict" is rebuilt as the fake-quant student. Without a
    checkpoint the call fails unless `allow_random_weights=True` (timing-only runs). The load
    record (path, sha256, key) is attached as `model.semdefect_ckpt_info`.
    """
    is_teacher = kind == "teacher" or (kind == "auto" and model_name.startswith("dinov2"))
    if not ckpt and not allow_random_weights:
        raise CheckpointError(f"no checkpoint given for {model_name!r}; benchmarking random weights needs "
                              "--allow-random-weights (timing only, never an accuracy row)")
    key, meta = None, {}
    if ckpt and not is_teacher:
        _, meta, key = read_checkpoint(ckpt)
        if meta.get("student_name") and meta["student_name"] != model_name:
            raise CheckpointError(f"--model-name {model_name!r} != checkpoint student_name {meta['student_name']!r}")
    if is_teacher:
        from semdefect.teacher import build_teacher

        model = build_teacher(name=model_name, num_classes=num_classes, pretrained=False, img_size=img_size)
    else:
        from semdefect.distill import build_student

        model = build_student(name=model_name, num_classes=num_classes, pretrained=False, img_size=img_size)
        if key == "qat_state_dict":
            from semdefect.quant.qat import insert_fake_quant

            model = insert_fake_quant(model, per_channel_weights=bool(meta.get("per_channel_weights", True)))
    info = load_state_strict(model, ckpt) if ckpt else {"path": None, "note": "random weights (timing only)"}
    model.semdefect_ckpt_info = info
    return model.eval()


def _parse_batch_sizes(s: str) -> tuple[int, ...]:
    return tuple(int(b) for b in s.split(",") if b.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m semdefect.bench.harness", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    p.add_argument("--model-name", default="efficientnet_b0")
    p.add_argument("--model-kind", choices=["auto", "teacher", "student"], default="auto")
    p.add_argument("--ckpt", default=None, help="checkpoint for eager/compile (and the parity reference)")
    p.add_argument("--allow-random-weights", action="store_true", help="eager/compile without --ckpt (timing only)")
    p.add_argument("--onnx", default=None, help=".onnx path for the ort backend")
    p.add_argument("--engine", default=None, help=".engine path for the trt backend")
    p.add_argument("--batch-sizes", default=",".join(str(b) for b in DEFAULT_BATCH_SIZES))
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", default="fp32", help="eager/compile: fp32|bf16|fp16; ort/trt: label only")
    p.add_argument("--tf32", choices=["on", "off"], default="off",
                   help="TF32 for fp32 matmul/conv (torch flags and ORT CUDA use_tf32); recorded; fp32 rows "
                        "become 'tf32' when on")
    p.add_argument("--memory-scope", choices=SCOPES, default="auto",
                   help="auto = nvml_process if pynvml imports, else torch_allocator; CPU = not_measured_cpu")
    p.add_argument("--cudnn-benchmark", choices=["on", "off"], default="on",
                   help="cuDNN autotuning (default on). 'off' isolates how much of the peak memory is "
                        "autotuner workspace rather than weights and activations; recorded in numerics")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--providers", default=None, help="comma list for ort, e.g. CUDAExecutionProvider,CPUExecutionProvider")
    p.add_argument("--threads", type=int, default=None, help="ort intra-op threads (laptop protocol: 4)")
    p.add_argument("--run-name", default=None, help="results/<run-name>/ (default: bench_<backend>)")
    p.add_argument("--results-root", default="results")
    p.add_argument("--append", action="store_true", help="append rows to an existing bench.csv")
    p.add_argument("--notes", default="")
    g = p.add_argument_group("parity (reference = eager fp32 from --ckpt)")
    g.add_argument("--parity-against-eager", action="store_true",
                   help="primary: real dataset images; secondary: N(0,1) noise diagnostic")
    g.add_argument("--parity-csv", default=_paths.REAL_CSV)
    g.add_argument("--parity-root", default=_paths.REAL_DATA_ROOT)
    g.add_argument("--parity-split-file", default=_paths.SPLIT_FILE)
    g.add_argument("--parity-split", choices=["train", "val", "test"], default="val")
    g.add_argument("--parity-n", type=int, default=64)
    g.add_argument("--parity-batch-size", type=int, default=8, help="1 for a batch-1 TensorRT engine")
    g.add_argument("--parity-atol", type=float, default=1e-3)
    g.add_argument("--parity-min-top1", type=float, default=1.0)
    g.add_argument("--parity-noise-only", action="store_true",
                   help="skip the real-image primary (diagnostic runs only; the row is then not admissible)")
    return p


def _input_errors(args) -> list[str]:
    errs = []
    need = {"eager": ("ckpt",), "compile": ("ckpt",), "ort": ("onnx",), "trt": ("engine",)}[args.backend]
    for attr in need:
        val = getattr(args, attr)
        if not val:
            if attr == "ckpt" and args.allow_random_weights:
                continue
            errs.append(f"--{attr} is required for --backend {args.backend}")
        elif not Path(val).is_file():
            errs.append(f"--{attr} file not found: {val}")
    for attr in ("ckpt", "onnx", "engine"):
        val = getattr(args, attr)
        if val and attr not in need and not Path(val).is_file():
            errs.append(f"--{attr} file not found: {val}")
    if args.engine and not str(args.engine).endswith(".engine"):
        errs.append(f"--engine must be a .engine file (repo convention), got {args.engine}")
    if args.parity_against_eager:
        if args.backend == "eager" and args.precision == "fp32":
            errs.append("--parity-against-eager on eager fp32 compares the reference with itself")
        if not args.ckpt:
            errs.append("--parity-against-eager needs --ckpt for the eager fp32 reference")
        if not args.parity_noise_only:
            for flag, val in (("--parity-csv", args.parity_csv), ("--parity-split-file", args.parity_split_file)):
                if not Path(val).is_file():
                    errs.append(f"{flag} not found: {val} (real-image parity is primary; pass the real data "
                                "paths, or --parity-noise-only for a diagnostic-only run)")
            if not Path(args.parity_root).is_dir():
                errs.append(f"--parity-root not found: {args.parity_root}")
        if args.parity_n % args.parity_batch_size:
            errs.append("--parity-n must be a multiple of --parity-batch-size")
    return errs


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    errs = _input_errors(args)
    if errs:
        for e in errs:
            print(f"[bench] error: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    from semdefect.common import seed_everything
    from semdefect.common.provenance import write_provenance

    seed_everything(args.seed, deterministic_torch=False)
    numerics = apply_numerics(tf32=args.tf32 == "on", cudnn_benchmark=args.cudnn_benchmark == "on")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.results_root) / (args.run_name or f"bench_{args.backend}")
    batch_sizes = _parse_batch_sizes(args.batch_sizes)
    tf32 = args.tf32 == "on"

    inputs = {k: {"path": v, "sha256": sha256_file(v)} for k, v in
              (("ckpt", args.ckpt), ("onnx", args.onnx), ("engine", args.engine)) if v}
    write_provenance(out_dir, split_file=args.parity_split_file if args.parity_against_eager else None,
                     checkpoints=[args.ckpt] if args.ckpt else [],
                     extra={"bench": {"inputs": inputs, "numerics": numerics, "args": vars(args), "device": device}})

    try:
        if args.backend in ("eager", "compile"):
            model = load_model(args.model_name, args.ckpt, kind=args.model_kind, img_size=args.img_size,
                               allow_random_weights=args.allow_random_weights)
            target: Any = model
            size_path = args.ckpt
            if args.backend == "eager":
                runner: Runner = TorchEagerRunner(precision=args.precision, channels_last=args.channels_last, tf32=tf32)
            else:
                runner = TorchCompileRunner(mode=args.compile_mode, precision=args.precision,
                                            channels_last=args.channels_last, tf32=tf32)
        elif args.backend == "ort":
            providers = args.providers.split(",") if args.providers else None
            runner = OnnxRuntimeRunner(providers=providers, intra_op_threads=args.threads, precision=args.precision,
                                       tf32=tf32)
            target, size_path = args.onnx, args.onnx
        else:
            runner = TensorRTRunner(precision=args.precision)
            target, size_path = args.engine, args.engine
        results = run_benchmark(runner, target, batch_sizes=batch_sizes, img_size=args.img_size,
                                warmup=args.warmup, iters=args.iters, device=device, seed=args.seed,
                                out_dir=out_dir, model_path_for_size=size_path, append=args.append,
                                extra_notes=args.notes, memory_scope=args.memory_scope,
                                meta_extra={"args": vars(args), "inputs": inputs, "numerics": numerics})
    except FATAL_ERRORS as exc:
        print(f"[bench] error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    for r in results:
        print(f"{r.backend:8s} {r.provider:28s} {r.precision:5s} bs={r.batch_size:3d} "
              f"p50={r.latency_p50_ms:9.3f}ms p99={r.latency_p99_ms:9.3f}ms ips={r.images_per_sec:10.1f} "
              f"mem={r.peak_mem_mb:8.1f}MB[{r.memory_scope}] {r.notes}")
    print(f"[bench] wrote {out_dir / 'bench.csv'}")
    if all(r.failed for r in results):
        print(f"[bench] error: every batch size failed for backend {args.backend!r}", file=sys.stderr)
        return EXIT_ALL_FAILED

    if args.parity_against_eager:
        try:
            ref_model = load_model(args.model_name, args.ckpt, kind=args.model_kind, img_size=args.img_size)
            ref = TorchEagerRunner()
            ref.prepare(ref_model, args.parity_batch_size, args.img_size, device)
            runner.prepare(target, args.parity_batch_size, args.img_size, device)
            real_x = real_info = None
            if not args.parity_noise_only:
                real_x, real_info = load_parity_images(args.parity_csv, args.parity_root, args.parity_split_file,
                                                       args.parity_split, args.parity_n, args.img_size, args.seed)
            g = torch.Generator().manual_seed(args.seed + 1)
            noise_x = torch.randn(args.parity_n, 3, args.img_size, args.img_size, generator=g)
            par = parity_report(ref, runner, real_x, real_info, noise_x, args.parity_atol, args.parity_min_top1,
                                args.parity_batch_size)
        except FATAL_ERRORS as exc:
            print(f"[bench] parity error ({type(exc).__name__}): {exc}", file=sys.stderr)
            return EXIT_BAD_INPUT
        with open(out_dir / "parity.json", "w") as f:
            json.dump(par, f, indent=2)
        prim = par["primary"]
        print(f"[bench] parity primary (real images): {prim}")
        print(f"[bench] parity secondary (noise diagnostic): {par.get('secondary_noise_diagnostic')}")
        ref.teardown()
        runner.teardown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
