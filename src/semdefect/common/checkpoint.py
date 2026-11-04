"""Strict checkpoint loading shared by teacher, distill, quant and bench (fail closed).

Every producer in this repo writes a dict checkpoint. Known state-dict keys, in lookup order:
    "model"               semdefect.teacher.train
    "student_state_dict"  semdefect.distill.train
    "qat_state_dict"      semdefect.quant (trained QAT fake-quant model)
    "teacher_state_dict", "state_dict", "model_state_dict"   other / external producers
A raw state dict (tensor values only) is also accepted. "module." prefixes are stripped.

`load_state_strict` raises CheckpointError on any missing or unexpected key unless the caller passes
an explicit allow-list of prefixes, so a wrong or mismatched checkpoint can never be benchmarked or
distilled from silently.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Optional

STATE_DICT_KEYS = ("model", "student_state_dict", "qat_state_dict", "teacher_state_dict", "state_dict", "model_state_dict")


class CheckpointError(RuntimeError):
    pass


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_checkpoint(path: str | Path) -> tuple[dict, dict, str]:
    """Return (state_dict, metadata, key_used). metadata holds the non-tensor top-level entries."""
    import torch

    p = Path(path)
    if not p.is_file():
        raise CheckpointError(f"checkpoint not found: {p}")
    obj = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return obj.state_dict(), {}, "<module>"
    if not isinstance(obj, dict):
        raise CheckpointError(f"unsupported checkpoint type {type(obj).__name__}: {p}")
    for key in STATE_DICT_KEYS:
        if key in obj and isinstance(obj[key], dict):
            meta = {k: v for k, v in obj.items() if k != key and not isinstance(v, dict)}
            return obj[key], meta, key
    if obj and all(hasattr(v, "shape") for v in obj.values()):
        return obj, {}, "<raw>"
    raise CheckpointError(f"no state dict found in {p}; top-level keys: {sorted(obj)[:12]}")


def load_state_strict(model, path: str | Path, allow_missing_prefixes: Iterable[str] = (),
                      allow_unexpected_prefixes: Iterable[str] = ()) -> dict:
    """Load `path` into `model`; raise CheckpointError on any key mismatch not explicitly allowed.

    Returns {"path", "sha256", "key", "meta", "missing", "unexpected"} for provenance.
    """
    sd, meta, key = read_checkpoint(path)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    am, au = tuple(allow_missing_prefixes), tuple(allow_unexpected_prefixes)
    bad_m = [k for k in missing if not (am and k.startswith(am))]
    bad_u = [k for k in unexpected if not (au and k.startswith(au))]
    if bad_m or bad_u:
        raise CheckpointError(
            f"checkpoint {path} (key {key!r}) does not match the model: {len(bad_m)} missing "
            f"(e.g. {bad_m[:3]}), {len(bad_u)} unexpected (e.g. {bad_u[:3]})")
    return {"path": str(path), "sha256": sha256_file(path), "key": key, "meta": meta,
            "missing": list(missing), "unexpected": list(unexpected)}


def checkpoint_meta(path: str | Path) -> Optional[dict]:
    """Non-tensor metadata of a checkpoint (e.g. student_name, img_size), or None if unreadable."""
    try:
        return read_checkpoint(path)[1]
    except CheckpointError:
        return None
