"""Run provenance: write <run_dir>/provenance.json at the start of every training, export or bench run.

Records what is needed to reproduce or audit a committed result: git commit and dirty state, command
line, Slurm job, host, GPU, library versions, numerics flags, and hashes of the split file and the
checkpoints used. Never records secrets or environment dumps.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .checkpoint import sha256_file


def _git(args: list[str]) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except Exception:
        return None


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for mod in ("torch", "torchvision", "timm", "onnx", "onnxruntime", "tensorrt", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def _torch_flags() -> dict:
    try:
        import torch

        d = {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "num_threads": torch.get_num_threads(),
        }
        if torch.cuda.is_available():
            d["gpu_name"] = torch.cuda.get_device_name(0)
            d["gpu_total_mem_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**20)
            d["bf16_supported"] = torch.cuda.is_bf16_supported()
        return d
    except Exception as e:  # pragma: no cover
        return {"error": repr(e)}


def collect_provenance(split_file: Optional[str | Path] = None, checkpoints: Iterable[str | Path] = (),
                       extra: Optional[dict] = None) -> dict[str, Any]:
    status = _git(["status", "--porcelain"])
    prov: dict[str, Any] = {
        "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(status) if status is not None else None,
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "slurm": {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST",
                                              "SLURM_CPUS_PER_TASK", "SLURM_JOB_ACCOUNT") if k in os.environ},
        "versions": _versions(),
        "torch": _torch_flags(),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
    }
    if split_file and Path(split_file).is_file():
        prov["split_file"] = {"path": str(split_file), "sha256": sha256_file(split_file)}
    ck = []
    for c in checkpoints:
        if c and Path(c).is_file():
            ck.append({"path": str(c), "sha256": sha256_file(c)})
    if ck:
        prov["checkpoints"] = ck
    if extra:
        prov.update(extra)
    return prov


def write_provenance(run_dir: str | Path, split_file: Optional[str | Path] = None,
                     checkpoints: Iterable[str | Path] = (), extra: Optional[dict] = None) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "provenance.json"
    out.write_text(json.dumps(collect_provenance(split_file, checkpoints, extra), indent=2, default=str))
    return out
