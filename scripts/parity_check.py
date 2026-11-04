"""Parity of eager vs torch.compile vs ONNX Runtime on REAL dataset images and on N(0,1) noise.

The benchmark harness's --parity-against-eager uses N(0,1) input. For a BatchNorm network that
input is far outside the training distribution and inflates logits, so absolute and even
relative differences on noise do not describe deployment behaviour. This script reports both
so the gap is explicit. Logits are compared with max abs diff, relative diff (max abs diff /
max |eager logit|) and top-1 agreement.

    PYTHONPATH=src python3 scripts/parity_check.py --ckpt results/<run>/best.pt --onnx <fp32.onnx> \
        --csv <carinthia.csv> --root <root> --split-file <splits.json> --img-size 64
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from semdefect.bench.harness import load_model
from semdefect.data import CarinthiaDataset, build_transforms


def stats(ref: np.ndarray, cand: np.ndarray) -> dict:
    d = np.abs(ref - cand)
    return {"max_abs_diff": float(d.max()), "rel_diff": float(d.max() / max(np.abs(ref).max(), 1e-12)),
            "top1_agreement": float((ref.argmax(1) == cand.argmax(1)).mean()), "max_abs_logit": float(np.abs(ref).max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model-name", default="efficientnet_b0")
    p.add_argument("--onnx", default=None)
    p.add_argument("--csv", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-compile", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    m = load_model(a.model_name, a.ckpt, kind="student")
    ds = CarinthiaDataset(a.csv, a.root, split_file=a.split_file, split=a.split, transform=build_transforms(a.img_size, train=False))
    real = torch.stack([ds[i][0] for i in range(min(a.n, len(ds)))])
    noise = torch.randn(real.shape, generator=torch.Generator().manual_seed(a.seed))
    out = {"n_images": int(real.shape[0]), "split": a.split, "note": "real = dataset images; noise = N(0,1) harness-style input"}
    with torch.no_grad():
        e_real, e_noise = m(real).numpy(), m(noise).numpy()
    if a.onnx:
        import onnxruntime as ort

        s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        name = s.get_inputs()[0].name
        out["ort_cpu"] = {"real": stats(e_real, s.run(None, {name: real.numpy()})[0]),
                          "noise": stats(e_noise, s.run(None, {name: noise.numpy()})[0])}
    if not a.no_compile:
        try:
            c = torch.compile(m)
            with torch.no_grad():
                out["torch_compile"] = {"real": stats(e_real, c(real).numpy()), "noise": stats(e_noise, c(noise).numpy())}
        except Exception as exc:  # pragma: no cover
            out["torch_compile"] = {"error": repr(exc)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
