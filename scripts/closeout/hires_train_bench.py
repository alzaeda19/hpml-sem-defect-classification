"""High-resolution teacher training feasibility (proposal secondary goal, approach step 2).

Measures one optimizer step of the DINOv2 ViT-B/14 teacher at 224, 518 and 1022 px for four
configurations, so the effect of each technique is isolated:

    fp32_math        FP32, standard (math) attention          - the baseline
    bf16_math        bf16 autocast, standard attention        - mixed precision only
    bf16_flash       bf16 autocast, FlashAttention-2 via SDPA - + FlashAttention
    bf16_flash_ckpt  as above + gradient checkpointing        - + activation recomputation

For every (resolution, config) cell it records:
    * max_batch       largest power-of-two batch whose training step fits in GPU memory
    * step_ms / img_s median step time and throughput at a fixed common batch
    * peak_mem_mb     torch allocator peak for that fixed-batch step
    * tokens          patch tokens per image ((img/14)^2 + 1 cls)

Inputs are random tensors and random labels: this is a systems measurement (time and memory do
not depend on pixel values or weights), not an accuracy run. Accuracy at native resolution is a
separate teacher fine-tune (see scripts/closeout/gpu_gapfill.sh, step C2).

The forced attention backend is verified with the profiler on the first measured step, the same
way job 53287 verified it: the run fails if a cell that asks for flash does not execute
`aten::_scaled_dot_product_flash_attention` in every block.

Usage (one A100):
    PYTHONPATH=src python scripts/closeout/hires_train_bench.py --out results/hires_train_bench
CPU smoke test (tiny, checks the code path only):
    PYTHONPATH=src python scripts/closeout/hires_train_bench.py --smoke --out results/hires_smoke
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

CONFIGS = {
    "fp32_math": dict(amp=False, backend="math", ckpt=False),
    "bf16_math": dict(amp=True, backend="math", ckpt=False),
    "bf16_flash": dict(amp=True, backend="flash", ckpt=False),
    "bf16_flash_ckpt": dict(amp=True, backend="flash", ckpt=True),
}
FLASH_OP = "aten::_scaled_dot_product_flash_attention"
MATH_OP = "aten::_scaled_dot_product_attention_math"


def sdpa_context(backend: str):
    if backend == "default":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel({"math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION}[backend])


def build(img: int, cfg: dict, device: str, model_name: str) -> nn.Module:
    from semdefect.teacher import build_teacher
    m = build_teacher(model_name, num_classes=6, pretrained=False, img_size=img, drop_path=0.0,
                      grad_checkpointing=cfg["ckpt"])
    return m.to(device).train()


def step_fn(model, opt, device, cfg, batch, img):
    x = torch.randn(batch, 3, img, img, device=device)
    y = torch.randint(0, 6, (batch,), device=device)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (cfg["amp"] and device == "cuda") \
        else nullcontext()

    def run():
        opt.zero_grad(set_to_none=True)
        with sdpa_context(cfg["backend"]), amp:
            loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return run


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def free(device):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def fits(img, cfg, device, model_name, batch) -> bool:
    model = opt = None
    try:
        model = build(img, cfg, device, model_name)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        run = step_fn(model, opt, device, cfg, batch, img)
        run()
        run()
        if device == "cuda":
            torch.cuda.synchronize()
        return True
    except RuntimeError as e:
        if is_oom(e):
            return False
        raise
    finally:
        del model, opt
        free(device)


def max_batch(img, cfg, device, model_name, cap) -> int:
    best, b = 0, 1
    while b <= cap:
        if not fits(img, cfg, device, model_name, b):
            break
        best, b = b, b * 2
    return best


def verify_backend(model, run, cfg, n_blocks) -> dict:
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=acts) as p:
        run()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    names = [e.name for e in p.events()]
    flash, math = names.count(FLASH_OP), names.count(MATH_OP)
    # forward + (recomputed forward under checkpointing) each call SDPA once per block
    ok = {"flash": flash >= n_blocks and math == 0, "math": math >= n_blocks and flash == 0}.get(cfg["backend"], True)
    return {"flash_calls": flash, "math_calls": math, "verified": bool(ok)}


def timed(img, cfg, device, model_name, batch, warmup, iters) -> dict:
    model = build(img, cfg, device, model_name)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    run = step_fn(model, opt, device, cfg, batch, img)
    try:
        for _ in range(warmup):
            run()
        check = verify_backend(model, run, cfg, len(getattr(model, "blocks", [])))
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        ms = []
        for _ in range(iters):
            if device == "cuda":
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                run()
                b.record()
                torch.cuda.synchronize()
                ms.append(a.elapsed_time(b))
            else:
                t = time.perf_counter()
                run()
                ms.append((time.perf_counter() - t) * 1e3)
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else float("nan")
        med = statistics.median(ms)
        return dict(step_ms=round(med, 3), img_s=round(batch * 1e3 / med, 2), peak_mem_mb=round(peak, 1), **check)
    except RuntimeError as e:
        if is_oom(e):
            return dict(step_ms=None, img_s=None, peak_mem_mb=None, oom=True)
        raise
    finally:
        del model, opt
        free(device)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="dinov2_vitb14")
    p.add_argument("--resolutions", default="224,518,1022")
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--fixed-batch", type=int, default=None,
                   help="common batch for timing at each resolution (default: largest batch every config fits, max 32)")
    p.add_argument("--cap", type=int, default=256, help="upper bound for the max-batch search")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--smoke", action="store_true", help="CPU code-path check: tiny ViT, 28/56 px, 1 iter")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.smoke:
        args.model, args.resolutions, args.cap, args.warmup, args.iters = "vit_tiny_patch16_224", "32,64", 2, 1, 1
    elif device != "cuda":
        print("needs a CUDA GPU (use --smoke on CPU)", file=sys.stderr)
        return 2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    resolutions = [int(r) for r in args.resolutions.split(",")]
    names = args.configs.split(",")
    if device != "cuda":  # flash needs CUDA; the smoke run only exercises the plumbing
        names = [n for n in names if CONFIGS[n]["backend"] == "math"]
    meta = dict(gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu", torch=torch.__version__,
                cuda=torch.version.cuda, model=args.model, tf32=False, inputs="random tensors, random labels",
                optimizer="AdamW lr=1e-5", warmup=args.warmup, iters=args.iters)
    rows = []
    for img in resolutions:
        mb = {n: max_batch(img, CONFIGS[n], device, args.model, args.cap) for n in names}
        print(f"[{img}px] max batch: {mb}", flush=True)
        fitting = [v for v in mb.values() if v > 0]
        fixed = args.fixed_batch or (min(min(fitting), 32) if fitting else 0)
        for n in names:
            row = dict(img_size=img, tokens=(img // 14) ** 2 + 1, config=n, max_batch=mb[n], batch=fixed,
                       **{k: v for k, v in CONFIGS[n].items()})
            if fixed and mb[n] >= fixed:
                row.update(timed(img, CONFIGS[n], device, args.model, fixed, args.warmup, args.iters))
            else:
                row.update(step_ms=None, img_s=None, peak_mem_mb=None, oom=True)
            if row.get("verified") is False:
                (out / "hires_train_bench.json").write_text(json.dumps(dict(meta=meta, rows=rows + [row]), indent=2))
                raise RuntimeError(f"attention backend not verified for {n} at {img}px: {row}")
            rows.append(row)
            print(json.dumps(row), flush=True)
            (out / "hires_train_bench.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2))
    with (out / "hires_train_bench.csv").open("w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}/hires_train_bench.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
