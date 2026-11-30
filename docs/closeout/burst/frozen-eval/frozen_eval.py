#!/usr/bin/env python3
"""SEM final evaluation only. Draft intentionally fails closed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone

COMMIT = "7b8a6aa406ed56c7f135c949b35459073794f64e"
STAGE = "hpml-sem-stage-2026-11-23"
SPLIT = "splits/carinthia_seed42.json"
SPLIT_SHA = "4431a2848ce6ddc8ba2243e40aab3286d0cf0f07cd1708160dd978f331f2b05d"
DATA = "data_real/carinthia"
CSV = f"{DATA}/data/carinthia.csv"
CSV_SHA = "040ea33ca45fc9dcd74fde2e811b1b576879d00afd1ba4383dc9dc01b0328905"
GPU = "NVIDIA A100-SXM4-40GB"
TORCH = "2.15.0+cu132"
CUDA = "13.2"
APPROVAL = "APPROVE_FROZEN_SEM_HELDOUT_V1"
LEDGER = "sem-final-holdout-v1"
BUNDLE = ("frozen_eval.py", "frozen_eval.sbatch")
CKPTS = {
    "teacher": "5339e7af602056593cde73158b71e7618d1d6fc1a507ccc18e99c3004549fc84",
    "ce": "7238c91fd226834afe1cd1606fb9bdf6a5e63728ab35eb637167cedc5799129a",
    "kd": "2dc7cd35c5523ce75163a511b44801ca73cbb6c4298e0a2cf04bcfaa649b4308",
}
SUFFIX = {"teacher": "teacher", "ce": "student_ce", "kd": "student_kd"}
BASE = {
    "teacher_eager_fp32_b1": ("teacher", "eager", "fp32", 1, None),
    "ce_eager_fp32_b1": ("ce", "eager", "fp32", 1, "teacher_eager_fp32_b1"),
    "ce_compiled_fp32_b1": ("ce", "compile", "fp32", 1, "ce_eager_fp32_b1"),
    "ce_eager_fp32_b64": ("ce", "eager", "fp32", 64, "ce_eager_fp32_b1"),
    "ce_bf16_contiguous_b64": ("ce", "eager", "bf16", 64, "ce_eager_fp32_b64"),
    "kd_eager_fp32_b1": ("kd", "eager", "fp32", 1, "ce_eager_fp32_b1"),
}
QUANT_ROLES = {"ptq", "trained_qat", "matched_fp32"}
HEX = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def ckpt_name(key):
    return f"results/semdefect_diag_20261123_seed42_j41659_{SUFFIX[key]}/best.pt"


def layout():
    scratch = Path(os.environ["SCRATCH"]).resolve()
    return scratch, scratch / STAGE, scratch / STAGE / "restored-repo"


def trusted_file(root, relative):
    require(isinstance(relative, str) and relative, "Artifact path is missing.")
    p = Path(relative)
    require(not p.is_absolute() and ".." not in p.parts, f"Non-relative artifact: {relative}")
    path = (root / p).resolve()
    require(path.is_relative_to(root) and path.is_file(), f"Missing or out-of-repo file: {relative}")
    return path


def verify(path, expected):
    require(isinstance(expected, str) and HEX.fullmatch(expected), f"Invalid SHA256 for {path.name}.")
    require(sha(path) == expected, f"SHA256 mismatch: {path}")


def parse_manifest(path):
    m = json.loads(path.read_text())
    require(type(m["schema"]) is int and m["schema"] == 1, "Unexpected freeze schema.")
    require(m["status"] in {"draft", "frozen"}, "Unexpected freeze state.")
    require(type(m["include_kd_ablation"]) is bool, "KD inclusion must be explicit.")
    require(m["split_sha256"] == SPLIT_SHA and m["dataset_csv_sha256"] == CSV_SHA,
            "Manifest split or dataset digest does not match the validated inputs.")
    if m["status"] == "frozen":
        require(isinstance(m["freeze_utc"], str) and
                datetime.fromisoformat(m["freeze_utc"]).utcoffset() == timezone.utc.utcoffset(None),
                "A UTC freeze timestamp is required.")
        for k in ("approved_by", "deployment_candidate", "validation_decision", "flashattention_scope"):
            require(isinstance(m[k], str) and len(m[k].strip()) > 3, f"Freeze requires {k}.")
        require(m["test_unseen_attestation"] is True, "Must attest test was not used for development.")
        require(m["bundle_sha256"].keys() == set(BUNDLE), "Freeze must sign off exact launcher files.")
        for name in BUNDLE:
            verify(Path(__file__).resolve().parent / name, m["bundle_sha256"][name])
    return m


def plan(m):
    config = {}
    for name, (key, backend, p, bs, ref) in BASE.items():
        if key != "kd" or m["include_kd_ablation"]:
            config[name] = dict(role=key, backend=backend, precision=p, batch=bs,
                                reference=ref, sha256=CKPTS[key], artifact=ckpt_name(key))
    extra = m["quant_candidates"]
    roles = set()
    for q in extra:
        name = q["name"]
        require(isinstance(name, str) and NAME.fullmatch(name) and name not in config, "Bad or duplicate candidate name.")
        role = q["role"]
        require(role in QUANT_ROLES and role not in roles, "Unexpected or duplicate quantization role.")
        roles.add(role)
        require(q["backend"] in {"trt", "ort_cpu", "ort_cuda", "eager"}, "Unknown quantization backend.")
        require(q["precision"] in {"fp32", "int8"}, "Invalid quant candidate precision.")
        require(type(q["batch"]) is int and q["batch"] in {1, 64}, "Frozen batch must be 1 or 64.")
        require(role == "matched_fp32" or q["backend"] != "eager", "Fake-quant eager is not deployed INT8.")
        require((q["precision"] == "fp32") == (role == "matched_fp32"), "Precision does not match quant role.")
        require(isinstance(q["validation_evidence"], str) and len(q["validation_evidence"].strip()) > 10,
                "Quantization candidate must have reviewed validation-only evidence.")
        config[name] = dict(q, reference=None)
    if roles:
        require(roles == QUANT_ROLES, "Quantization comparisons require PTQ, trained QAT and matched FP32 together.")
        require(len({q["batch"] for q in extra}) == 1 and len({q["backend"] for q in extra}) == 1,
                "Quantization candidates must use a matched backend and batch.")
        ref = next(q["name"] for q in extra if q["role"] == "matched_fp32")
        for q in extra:
            if q["name"] != ref:
                config[q["name"]]["reference"] = ref
        if extra[0]["backend"] == "ort_cpu":
            require(m["deployment_candidate"] not in {q["name"] for q in extra},
                    "CPU-only quantization is diagnostic, not A100 deployment.")
    if m["status"] == "frozen":
        require(m["flashattention_scope"] in {"separate_validated_experiment", "not_claimed"},
                "Record FlashAttention as separately validated or not claimed.")
        if not roles:
            require(m["quantization_disposition"] == "excluded_unmet" and
                    isinstance(m["quantization_exclusion_reason"], str) and
                    len(m["quantization_exclusion_reason"].strip()) >= 30,
                    "Core quantization must be validated or explicitly frozen as an unmet target.")
        else:
            require(m["quantization_disposition"] == "include_validated", "Mark reviewed quantization rows include_validated.")
        require(m["deployment_candidate"] in config and
                config[m["deployment_candidate"]]["role"] not in {"teacher", "matched_fp32"},
                "Select a student deployment candidate on validation before opening holdout.")
    return config


def verify_inputs(base, repo, config):
    require(repo.is_dir(), f"Missing staged repo: {repo}")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    require(git("rev-parse", "HEAD") == COMMIT, "Wrong staged commit.")
    require(not git("status", "--porcelain", "--untracked-files=no"), "Staged tracked files must match the pinned commit.")
    require(not git("ls-files", "--others", "--exclude-standard", "--", "src", "splits"),
            "Unexpected untracked code or split files.")
    require(not (base / LEDGER).exists(), f"One-use ledger already exists: {base / LEDGER}")
    verify(trusted_file(repo, SPLIT), SPLIT_SHA)
    verify(trusted_file(repo, CSV), CSV_SHA)
    require((repo / DATA / "data/images").is_dir(), "Image root is missing.")
    for artifact, digest in {(c["artifact"], c["sha256"]) for c in config.values()}:
        verify(trusted_file(repo, artifact), digest)


def reserve(base, receipt):
    ledger = base / LEDGER
    ledger.mkdir(mode=0o700)
    write_json(ledger / "claimed.json", receipt)
    return ledger


def authorize(m, token, approved_sha, digest):
    require(m["status"] == "frozen", "Draft cannot open holdout. Freeze scope and candidates first.")
    require(token == APPROVAL and approved_sha == digest, "Explicit approval and exact reviewed manifest SHA256 required.")
    require(os.environ.get("SLURM_JOB_ID", "").isdigit(), "Use the reviewed Burst Slurm launcher.")


def prepare(scratch, repo, config):
    # Imports and random-input checks only. No dataset construction here.
    os.chdir(repo)
    os.environ["OMP_NUM_THREADS"] = os.environ.get("SLURM_CPUS_PER_TASK", "8")
    os.environ.update(HF_HOME=str(scratch / "hf_cache"), TORCH_HOME=str(scratch / "torch_cache"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCHINDUCTOR_CACHE_DIR=str(
                          scratch / STAGE / f"freeze-inductor-{os.environ['SLURM_JOB_ID']}"))
    sys.path.insert(0, str(repo / "src"))
    import torch
    import semdefect
    from semdefect.bench.backends import OnnxRuntimeRunner, TensorRTRunner, TorchCompileRunner, TorchEagerRunner
    from semdefect.bench.harness import load_model
    require(Path(semdefect.__file__).resolve().is_relative_to(repo / "src"), "Unexpected Python package source.")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == GPU, f"Expected exactly one {GPU}.")
    require(torch.__version__ == TORCH and torch.version.cuda == CUDA, "Unexpected validated PyTorch/CUDA build.")
    require(torch.cuda.is_bf16_supported(), "BF16 not available.")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch._dynamo.config.suppress_errors = False
    runners = {}
    for name, c in config.items():
        backend = c["backend"]
        device = "cpu" if backend == "ort_cpu" else "cuda:0"
        artifact = str(trusted_file(repo, c["artifact"]))
        if backend in {"eager", "compile"}:
            teacher = c["role"] == "teacher"
            artifact = load_model("dinov2_vitb14" if teacher else "efficientnet_b0", artifact,
                                  kind="teacher" if teacher else "student", img_size=224)
            if backend == "compile":
                runner = TorchCompileRunner(precision="fp32", backend="inductor", mode="default", dynamic=False)
            else:
                runner = TorchEagerRunner(precision=c["precision"], channels_last=False)
        elif backend == "trt":
            runner = TensorRTRunner(precision=c["precision"])
        else:
            providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider"]
            runner = OnnxRuntimeRunner(providers=providers, precision=c["precision"], intra_op_threads=8, tf32=False)
        runner.prepare(artifact, c["batch"], 224, device)
        if backend.startswith("ort_"):
            require(runner.provider == providers[0], "Requested ONNX provider is not active.")
        if backend == "compile":
            require(runner.compile_ok and runner._compiled is not None and "/inductor:default" in runner.provider,
                    "Compilation failed or fell back to eager before holdout.")
        probe_input = torch.zeros(c["batch"], 3, 224, 224, device=device if backend == "ort_cuda" else "cpu")
        probe = runner.run(probe_input)
        require(tuple(probe.shape) == (c["batch"], 6) and torch.isfinite(probe).all().item(),
                f"Synthetic probe failed: {name}")
        runners[name] = runner
        print(f"Synthetic precheck OK: {name}, provider={runner.provider}", flush=True)
    return torch, semdefect.CLASS_NAMES, runners


def infer(runner, config, images):
    if config["backend"] == "ort_cuda":
        images = images.to("cuda:0")
    return runner.run(images).detach().float().cpu()


def evaluate(torch, labels_order, runners, config, repo, m, ledger, receipt):
    from torch.utils.data import DataLoader
    from semdefect.common.metrics import classification_report
    from semdefect.data.dataset import CarinthiaDataset, build_transforms
    split = json.loads((repo / SPLIT).read_text())
    groups = {key: set(split[key]) for key in ("train", "val", "test")}
    require(all(len(groups[k]) == len(split[k]) for k in groups) and bool(groups["test"]), "Invalid split cardinality.")
    require(not any(groups[a] & groups[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))),
            "Train/val/test overlap.")
    del split, groups["train"], groups["val"]
    ds = CarinthiaDataset(repo / CSV, repo / DATA, split_file=repo / SPLIT, split="test",
                          transform=build_transforms(224, train=False), channels=3, crop_right_px=4)
    require(len(ds) == len(groups["test"]) and set(ds.file_names) == groups["test"], "Test split misalignment.")
    # Read each image once. Pad only synthetic zeros for batch-64 residual; discard padding outputs.
    pieces = {name: [] for name in runners}
    labels = []
    for images, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        n = len(y)
        labels.append(y)
        for name, runner in runners.items():
            c = config[name]
            if c["backend"] == "compile":
                require(runner.compile_ok and runner._compiled is not None, "Compiled path is no longer active.")
            if c["batch"] == 1:
                out = torch.cat([infer(runner, c, images[i:i+1]) for i in range(n)])
            else:
                x = images if n == 64 else torch.cat((images, images.new_zeros((64-n, *images.shape[1:]))))
                out = infer(runner, c, x)[:n]
            require(tuple(out.shape) == (n, 6) and torch.isfinite(out).all().item(),
                    f"Invalid output: {name}.")
            pieces[name].append(out)
    y = torch.cat(labels)
    values = {name: torch.cat(outputs) for name, outputs in pieces.items()}
    preds = {name: scores.argmax(-1) for name, scores in values.items()}
    scores = {name: classification_report(y.numpy(), pred.numpy(), 6, list(labels_order)).as_dict()
              for name, pred in preds.items()}
    comparisons = {}
    for name, c in config.items():
        ref = c["reference"]
        if not ref:
            continue
        d = (values[name].double() - values[ref].double()).abs()
        matches = int((preds[name] == preds[ref]).sum())
        delta = 100 * (scores[ref]["macro_f1_4"] - scores[name]["macro_f1_4"])
        atol = 0.001 if c["backend"] == "compile" else (0.1 if c["precision"] == "bf16" else None)
        min_agreement = 1.0 if c["backend"] == "compile" else (0.99 if c["precision"] == "bf16" else None)
        comparisons[name] = dict(reference=ref, agreement_count=matches, top1_agreement=matches/len(y),
                                 four_class_f1_drop_pp=delta, max_abs_logit_diff=float(d.max()),
                                 mean_abs_logit_diff=float(d.mean()), historical_logit_atol=atol,
                                 historical_min_top1_agreement=min_agreement,
                                 within_historical_logit_atol=(float(d.max()) <= atol if atol is not None else None),
                                 passes_historical_parity=(float(d.max()) <= atol and matches/len(y) >= min_agreement
                                                           if atol is not None else None))
    winner = m["deployment_candidate"]
    drop = 100 * (scores["teacher_eager_fp32_b1"]["macro_f1_4"] - scores[winner]["macro_f1_4"])
    write_json(ledger / "summary.json", dict(receipt, status="completed", finished_utc=now(), split="test",
               n=len(y), heldout_opened=True, results=scores, comparisons=comparisons,
               provider={name: r.provider for name, r in runners.items()},
               compiled_fp32_verified=runners["ce_compiled_fp32_b1"].compile_ok,
               validated_deployment_candidate=winner, teacher_reference="teacher_eager_fp32_b1",
               teacher_four_class_f1_drop_pp=drop, proposal_max_drop_pp=1.0, within_proposal_drop=drop <= 1.0,
               padded_final_batch_to=64, timing_remeasured=False))
    print(f"FINISH: sealed aggregate and per-class results at {ledger / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--gpu-smoke", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--approval")
    parser.add_argument("--approved-sha256")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    digest = sha(manifest)
    m = parse_manifest(manifest)
    require(sha(manifest) == digest, "Manifest changed while reading.")
    config = plan(m)
    scratch, base, repo = layout()
    if args.evaluate:
        authorize(m, args.approval, args.approved_sha256, digest)
    verify_inputs(base, repo, config)
    print(f"Preflight OK ({m['status']}): repository, opaque CSV/split bytes, and artifacts match. manifest_sha256={digest}")
    if args.preflight:
        return
    require(os.environ.get("SLURM_JOB_ID", "").isdigit(), "GPU smoke requires a Burst Slurm job.")
    torch, class_names, runners = prepare(scratch, repo, config)
    if args.gpu_smoke:
        print("GPU SMOKE COMPLETE: synthetic inputs only; holdout not opened.", flush=True)
        return
    verify_inputs(base, repo, config)
    require(sha(manifest) == digest, "Reviewed manifest changed before test.")
    receipt = dict(status="claimed_before_test_read", utc=now(), host=socket.gethostname(),
                   job_id=os.environ["SLURM_JOB_ID"], manifest=m, manifest_sha256=digest, candidates=config,
                   repo_commit=COMMIT, split_sha256=SPLIT_SHA, dataset_csv_sha256=CSV_SHA,
                   preprocessing="grayscale replicated RGB, crop right 4px, 224px, ImageNet normalize",
                   torch=TORCH, cuda=CUDA, gpu=GPU, tf32=False)
    ledger = reserve(base, receipt)
    try:
        evaluate(torch, class_names, runners, config, repo, m, ledger, receipt)
    except BaseException as exc:
        write_json(ledger / "incomplete.json", {"utc": now(), "exception_type": type(exc).__name__,
                   "holdout_may_have_been_opened": True, "do_not_retry_automatically": True})
        raise SystemExit("Held-out run was interrupted. One-use ledger stays locked; no per-image diagnostics published.") from None


if __name__ == "__main__":
    main()
