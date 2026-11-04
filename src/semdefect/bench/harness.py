"""Benchmark harness: time any Runner over a batch-size sweep and write bench.csv.

Protocol (full text in docs/BENCH_PROTOCOL.md):

* one fixed random input per batch size, generated from `seed`;
* `warmup` untimed forward passes, then `iters` timed passes;
* on CUDA, `torch.cuda.synchronize()` before and after every timed call so the wall
  clock covers the whole kernel sequence; on CPU `time.perf_counter()` brackets the call;
* latency percentiles are computed over the per-call list with numpy's default linear
  interpolation (`np.percentile(lat, 50 / 90 / 99)`);
* `peak_mem_mb` is `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`
  at the start of each batch size; it is 0 on CPU with a note;
* `images_per_sec = batch_size / (p50 latency in seconds)`.

CLI:
    python -m semdefect.bench.harness --backend eager --model-name efficientnet_b0 \
        --ckpt results/student/best.pt --batch-sizes 1,8,64 --img-size 224 --run-name student_eager
    python -m semdefect.bench.harness --backend ort --onnx results/export/student.onnx --providers CUDAExecutionProvider
    python -m semdefect.bench.harness --backend trt --engine results/export/student.engine
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import torch

from .backends import (
    BACKENDS,
    NotAvailable,
    OnnxRuntimeRunner,
    Runner,
    TensorRTRunner,
    TorchCompileRunner,
    TorchEagerRunner,
    make_runner,
)

# Column order is a shared contract (docs/BENCH_PROTOCOL.md). Do not reorder.
BENCH_COLUMNS = [
    "backend", "provider", "precision", "batch_size", "img_size", "warmup", "iters",
    "latency_p50_ms", "latency_p90_ms", "latency_p99_ms", "images_per_sec",
    "peak_mem_mb", "model_size_mb", "device", "notes",
]

DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)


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
    notes: str = ""
    latencies_ms: list[float] = field(default_factory=list)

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


def time_runner(runner: Runner, x: torch.Tensor, warmup: int, iters: int, device: torch.device) -> list[float]:
    """Return per-call latencies in milliseconds for `iters` timed forward passes."""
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
) -> list[BenchResult]:
    """Benchmark `runner` on `model_or_path` across `batch_sizes`.

    Returns one BenchResult per batch size. If `out_dir` is given, writes
    `<out_dir>/bench.csv` (columns = BENCH_COLUMNS) and `<out_dir>/bench_meta.json`.
    `runner.prepare` is called once per batch size because TensorRT engines and
    torch.compile graphs are shape-specialised; eager runners just re-use the module.
    A runner failure for one batch size (for example OOM at 64) is recorded as a row
    with NaN latencies and the error in `notes` rather than aborting the sweep.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    results: list[BenchResult] = []
    for bs in batch_sizes:
        bs = int(bs)
        x = torch.randn(bs, 3, img_size, img_size, generator=gen, dtype=torch.float32).to(dev)
        notes: list[str] = []
        if extra_notes:
            notes.append(extra_notes)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        else:
            notes.append("cpu: peak_mem_mb not measured (0)")
        try:
            runner.prepare(model_or_path, bs, img_size, dev)
            lat = time_runner(runner, x, warmup, iters, dev)
            stats = summarize(lat, bs)
        except Exception as exc:  # noqa: BLE001
            lat = []
            stats = {k: float("nan") for k in ("latency_p50_ms", "latency_p90_ms", "latency_p99_ms", "images_per_sec")}
            msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            notes.append(f"FAILED {type(exc).__name__}: {msg[:160]}")
        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0
        size_mb = runner.model_size_mb
        if model_path_for_size is not None and Path(model_path_for_size).exists():
            size_mb = Path(model_path_for_size).stat().st_size / (1024.0 * 1024.0)
        if runner.notes:
            notes.extend(runner.notes)
        results.append(BenchResult(
            backend=runner.name, provider=runner.provider, precision=runner.precision,
            batch_size=bs, img_size=img_size, warmup=warmup, iters=iters,
            peak_mem_mb=peak_mb, model_size_mb=size_mb, device=str(dev),
            notes="; ".join(dict.fromkeys(notes)), latencies_ms=lat, **stats,
        ))
        runner.teardown()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_bench_csv(results, out_dir / "bench.csv", append=append)
        meta = collect_meta(meta_extra)
        meta["runner"] = repr(runner)
        meta["img_size"] = img_size
        meta["warmup"] = warmup
        meta["iters"] = iters
        meta["seed"] = seed
        meta["batch_sizes"] = [int(b) for b in batch_sizes]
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
) -> ParityResult:
    """Compare two prepared runners on the same inputs.

    Reports the max / mean absolute logit difference and the top-1 agreement rate.
    `passed` is True when `max_abs_logit_diff <= atol` AND agreement >= `min_top1_agreement`.
    For INT8 or FP16 candidates the logit tolerance is expected to fail; use a looser
    atol and judge on top-1 agreement (and on the macro-F1 from the full eval, which
    is the number that goes in the report). Both runners must already be prepared.
    """
    max_diff = 0.0
    sum_diff = 0.0
    n = 0
    agree = 0
    for x in _iter_batches(loader_or_tensor, batch_size):
        ref = reference_runner.run(x).detach().float().cpu()
        cand = candidate_runner.run(x).detach().float().cpu()
        if ref.shape != cand.shape:
            raise ValueError(f"logit shape mismatch: reference {tuple(ref.shape)} vs candidate {tuple(cand.shape)}")
        diff = (ref - cand).abs()
        max_diff = max(max_diff, float(diff.max()))
        sum_diff += float(diff.sum())
        n_elem = diff.numel()
        agree += int((ref.argmax(1) == cand.argmax(1)).sum())
        n += int(x.shape[0])
    mean_diff = sum_diff / max(1, n * (ref.shape[1] if n else 1))
    top1 = agree / n if n else 0.0
    return ParityResult(
        n_images=n, max_abs_logit_diff=max_diff, mean_abs_logit_diff=mean_diff,
        top1_agreement=top1, passed=bool(max_diff <= atol and top1 >= min_top1_agreement), atol=atol,
    )


# --------------------------------------------------------------------------------------
# Model loading for the CLI (lazy imports: other workstreams' packages may not exist yet)
# --------------------------------------------------------------------------------------
def load_model(model_name: str, ckpt: Optional[str], num_classes: int = 6, kind: str = "auto") -> torch.nn.Module:
    """Build a model by name and optionally load a state_dict checkpoint.

    Resolution order: `semdefect.teacher.build_teacher` for names starting with
    "dinov2" (or kind="teacher"), `semdefect.distill.build_student` otherwise; if those
    packages are not importable, fall back to `timm.create_model(pretrained=False)`.
    Checkpoints may be a raw state_dict or a dict with "state_dict" / "model" keys.
    """
    model: Optional[torch.nn.Module] = None
    is_teacher = kind == "teacher" or (kind == "auto" and model_name.startswith("dinov2"))
    try:
        if is_teacher:
            from semdefect.teacher import build_teacher  # lazy, owned by WS2

            model = build_teacher(name=model_name, num_classes=num_classes)
        else:
            from semdefect.distill import build_student  # lazy, owned by WS3

            model = build_student(name=model_name, num_classes=num_classes)
    except Exception as exc:  # noqa: BLE001
        print(f"[bench] falling back to timm for {model_name!r} ({type(exc).__name__}: {exc})", file=sys.stderr)
        import timm

        model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    if ckpt:
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(obj, torch.nn.Module):
            return obj
        sd = obj
        # "student_state_dict" is what semdefect.distill.train writes; "model" is what
        # semdefect.teacher.train writes. Missing "student_state_dict" here made the student
        # benches run on random weights (found by the 2026-11-03 synthetic CPU smoke run).
        for key in ("state_dict", "model", "model_state_dict", "student_state_dict", "teacher_state_dict"):
            if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
                sd = obj[key]
                break
        sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"[bench] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}", file=sys.stderr)
    return model.eval()


def _parse_batch_sizes(s: str) -> tuple[int, ...]:
    return tuple(int(b) for b in s.split(",") if b.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m semdefect.bench.harness", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    p.add_argument("--model-name", default="efficientnet_b0")
    p.add_argument("--model-kind", choices=["auto", "teacher", "student"], default="auto")
    p.add_argument("--ckpt", default=None, help="state_dict checkpoint for eager/compile")
    p.add_argument("--onnx", default=None, help=".onnx path for the ort backend")
    p.add_argument("--engine", default=None, help=".engine path for the trt backend")
    p.add_argument("--batch-sizes", default=",".join(str(b) for b in DEFAULT_BATCH_SIZES))
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", default="fp32", help="eager/compile: fp32|bf16|fp16; ort/trt: label only")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--providers", default=None, help="comma list for ort, e.g. CUDAExecutionProvider,CPUExecutionProvider")
    p.add_argument("--threads", type=int, default=None, help="ort intra-op threads (laptop protocol: 4)")
    p.add_argument("--run-name", default=None, help="results/<run-name>/ (default: bench_<backend>)")
    p.add_argument("--results-root", default="results")
    p.add_argument("--append", action="store_true", help="append rows to an existing bench.csv")
    p.add_argument("--parity-against-eager", action="store_true",
                   help="also run run_parity(eager fp32, this backend) on 64 random images")
    p.add_argument("--parity-atol", type=float, default=1e-3)
    p.add_argument("--notes", default="")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    from semdefect.common import seed_everything

    seed_everything(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.results_root) / (args.run_name or f"bench_{args.backend}")
    batch_sizes = _parse_batch_sizes(args.batch_sizes)

    if args.backend in ("eager", "compile"):
        model = load_model(args.model_name, args.ckpt, kind=args.model_kind)
        target: Any = model
        size_path = args.ckpt
        if args.backend == "eager":
            runner: Runner = TorchEagerRunner(precision=args.precision, channels_last=args.channels_last)
        else:
            runner = TorchCompileRunner(mode=args.compile_mode, precision=args.precision, channels_last=args.channels_last)
    elif args.backend == "ort":
        if not args.onnx:
            raise SystemExit("--onnx is required for --backend ort")
        providers = args.providers.split(",") if args.providers else None
        runner = OnnxRuntimeRunner(providers=providers, intra_op_threads=args.threads, precision=args.precision)
        target, size_path = args.onnx, args.onnx
    else:
        if not args.engine:
            raise SystemExit("--engine is required for --backend trt")
        runner = TensorRTRunner(precision=args.precision)
        target, size_path = args.engine, args.engine

    try:
        results = run_benchmark(runner, target, batch_sizes=batch_sizes, img_size=args.img_size,
                                warmup=args.warmup, iters=args.iters, device=device, seed=args.seed,
                                out_dir=out_dir, model_path_for_size=size_path, append=args.append,
                                extra_notes=args.notes, meta_extra={"args": vars(args)})
    except NotAvailable as exc:
        print(f"[bench] backend {args.backend!r} not available: {exc}", file=sys.stderr)
        return 2
    for r in results:
        print(f"{r.backend:8s} {r.provider:28s} {r.precision:5s} bs={r.batch_size:3d} "
              f"p50={r.latency_p50_ms:9.3f}ms p99={r.latency_p99_ms:9.3f}ms ips={r.images_per_sec:10.1f} "
              f"mem={r.peak_mem_mb:8.1f}MB {r.notes}")
    print(f"[bench] wrote {out_dir / 'bench.csv'}")

    if args.parity_against_eager and args.backend != "eager":
        ref_model = load_model(args.model_name, args.ckpt, kind=args.model_kind)
        ref = TorchEagerRunner()
        ref.prepare(ref_model, 8, args.img_size, device)
        runner.prepare(target, 8, args.img_size, device)
        g = torch.Generator().manual_seed(args.seed + 1)
        xs = torch.randn(64, 3, args.img_size, args.img_size, generator=g).to(device)
        par = run_parity(ref, runner, xs, atol=args.parity_atol)
        with open(out_dir / "parity.json", "w") as f:
            json.dump(par.as_dict(), f, indent=2)
        print(f"[bench] parity: {par}")
        ref.teardown()
        runner.teardown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
