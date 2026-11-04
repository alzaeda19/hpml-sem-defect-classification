"""Inference profiling for the teacher (and any [B,3,H,W] -> logits model).

Library:
    profile_model(model, batch_size, img_size, device, steps=20, warmup=5) -> dict

CLI:
    python -m semdefect.teacher.profile --model dinov2_vitb14 --batch-size 32 --img-size 224 \
        --out results/teacher_profile_224 [--checkpoint results/teacher_dinov2_224/best.pt] [--no-pretrained]

Reports forward latency p50/p99 (ms per batch), images/sec, peak memory, parameter count,
and on CUDA writes a PyTorch Profiler table of the top-15 CUDA kernels by time. It also
prints the Nsight Systems command line to run for a timeline; it never runs nsys itself.

Numerics: profiling is a benchmark, so it does NOT use deterministic cuDNN. `main` seeds with
`seed_everything(seed, deterministic_torch=False)` and sets `torch.backends.cudnn.benchmark = True`;
the TF32 / cuDNN flags in effect are recorded under "numerics" in metrics.json. A checkpoint is loaded
with `semdefect.common.checkpoint.load_state_strict` (any key mismatch fails), and
`<out>/provenance.json` is written before timing starts.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REQUIRED_KEYS = (
    "model", "device", "batch_size", "img_size", "dtype", "steps", "warmup",
    "latency_ms_p50", "latency_ms_p99", "latency_ms_mean", "images_per_sec",
    "peak_memory_mb", "peak_memory_note", "num_params", "kernel_table_path",
)


def numerics_flags() -> dict:
    """TF32 / cuDNN flags in effect (recorded with every profile result)."""
    return {
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(device: torch.device, dtype: str):
    import contextlib

    if device.type == "cuda" and dtype in ("bf16", "fp16"):
        return torch.autocast("cuda", dtype=torch.bfloat16 if dtype == "bf16" else torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def profile_model(model: nn.Module, batch_size: int, img_size: int, device: str | torch.device,
                  steps: int = 20, warmup: int = 5, dtype: str = "fp32", out_dir: str | Path | None = None,
                  kernel_table_top: int = 15) -> dict:
    """Time `steps` forward passes of a random batch and return a metrics dict.

    Peak memory is `torch.cuda.max_memory_allocated` on CUDA; on CPU it is reported as 0
    with an explanatory note, because PyTorch has no equivalent CPU allocator counter.
    """
    device = torch.device(device)
    model = model.to(device).eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with _autocast(device, dtype):
        for _ in range(warmup):
            model(x)
        _sync(device)
        lat = []
        for _ in range(steps):
            t = time.perf_counter()
            model(x)
            _sync(device)
            lat.append((time.perf_counter() - t) * 1000.0)
    lat = np.asarray(lat)

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / 2**20
        note = "torch.cuda.max_memory_allocated during warmup+timed forward passes"
    else:
        peak_mb = 0.0
        note = "CPU run: torch has no allocator peak counter for CPU, reported as 0"

    kernel_table_path = None
    if device.type == "cuda":
        kernel_table_path = _kernel_table(model, x, device, dtype, out_dir, kernel_table_top)

    result = {
        "model": getattr(model, "semdefect_timm_name", type(model).__name__),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "batch_size": int(batch_size),
        "img_size": int(img_size),
        "dtype": dtype,
        "steps": int(steps),
        "warmup": int(warmup),
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p99": float(np.percentile(lat, 99)),
        "latency_ms_mean": float(lat.mean()),
        "latency_ms_per_image_p50": float(np.percentile(lat, 50) / batch_size),
        "images_per_sec": float(batch_size / (lat.mean() / 1000.0)),
        "peak_memory_mb": float(peak_mb),
        "peak_memory_note": note,
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "kernel_table_path": str(kernel_table_path) if kernel_table_path else None,
        "torch_version": torch.__version__,
        "numerics": numerics_flags(),
    }
    return result


def _kernel_table(model, x, device, dtype, out_dir, top: int):
    """Write a top-N CUDA kernel table via torch.profiler. Returns the path or None."""
    try:
        from torch.profiler import ProfilerActivity, profile
    except ImportError:
        return None
    out_dir = Path(out_dir) if out_dir else Path("results") / "teacher_profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cuda_kernels_top15.txt"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        with _autocast(device, dtype):
            for _ in range(5):
                model(x)
        _sync(device)
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=top)
    path.write_text(table)
    return path


def nsys_command(script_args: list[str], out_name: str = "teacher_profile") -> str:
    """The Nsight Systems command the user should run on Greene (not executed here)."""
    py = " ".join(shlex.quote(a) for a in script_args)
    return (
        f"nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none "
        f"--force-overwrite=true -o {out_name} python -m semdefect.teacher.profile {py}"
    )


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Profile teacher inference.")
    p.add_argument("--model", default="dinov2_vitb14")
    p.add_argument("--checkpoint", default=None, help="optional results/<run>/best.pt to load")
    p.add_argument("--num-classes", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-pretrained", action="store_true", help="build with random weights (offline)")
    p.add_argument("--out", default=None, help="output dir, default results/teacher_profile_<model>_<img>")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    from semdefect.common.checkpoint import checkpoint_meta, load_state_strict
    from semdefect.common.provenance import write_provenance
    from semdefect.common.seed import seed_everything

    from .model import build_teacher

    # Benchmark numerics: no deterministic cuDNN, autotuner on.
    seed_everything(args.seed, deterministic_torch=False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.out or f"results/teacher_profile_{args.model}_{args.img_size}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pretrained = (not args.no_pretrained) and args.checkpoint is None
    write_provenance(out_dir, checkpoints=[args.checkpoint] if args.checkpoint else [],
                     extra={"run_kind": "teacher_profile",
                            "flags": {**vars(args), "pretrained": pretrained, **numerics_flags()}})

    build_img = args.img_size
    if args.checkpoint:
        # Build at the resolution the checkpoint was trained at (ViT pos-embed shape), then run at
        # --img-size through dynamic_img_size.
        meta = checkpoint_meta(args.checkpoint) or {}
        build_img = int(meta.get("img_size", args.img_size))
    model = build_teacher(args.model, num_classes=args.num_classes, pretrained=pretrained, img_size=build_img, drop_path=0.0)
    ckpt_info = None
    if args.checkpoint:
        ckpt_info = load_state_strict(model, args.checkpoint)
        ckpt_info.pop("meta", None)

    res = profile_model(model, args.batch_size, args.img_size, device, steps=args.steps, warmup=args.warmup,
                        dtype=args.dtype, out_dir=out_dir)
    res["checkpoint"] = ckpt_info
    res["pretrained_backbone"] = bool(pretrained)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(out_dir / "config.yaml", "w") as f:
        import yaml

        yaml.safe_dump(vars(args), f, sort_keys=False)
    print(json.dumps(res, indent=2))
    script_args = [a for a in (argv if argv is not None else sys.argv[1:])]
    print("\nTo capture a Nsight Systems timeline on Greene, run (not executed here):")
    print("  " + nsys_command(script_args, out_name=str(out_dir / "nsys_teacher")))
    return res


if __name__ == "__main__":
    main()
