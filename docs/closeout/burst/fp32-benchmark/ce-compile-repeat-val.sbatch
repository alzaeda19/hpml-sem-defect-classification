#!/usr/bin/env bash
#SBATCH --job-name=hpml-sem-ce-repeat-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=sem-ce-repeat-val-%j.log
set -euo pipefail
umask 077
base="${SCRATCH:?Missing Burst scratch}/hpml-sem-stage-2026-11-23"
py="$SCRATCH/venvs/semdefect/bin/python"
out="$base/ce-compile-repeat-val-${SLURM_JOB_ID:?Run through sbatch}"
cd "$base/restored-repo"
test "$(git rev-parse HEAD)" = 7b8a6aa406ed56c7f135c949b35459073794f64e
git diff --quiet HEAD --
ckpt=results/semdefect_diag_20261123_seed42_j41659_student_ce/best.pt
printf '%s  %s\n' 7238c91fd226834afe1cd1606fb9bdf6a5e63728ab35eb637167cedc5799129a "$ckpt" | sha256sum -c -
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$SCRATCH/hf_cache" TORCH_HOME="$SCRATCH/torch_cache" HF_HUB_OFFLINE=1
"$py" -c 'import torch; assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name(0); print(torch.__version__, torch.cuda.get_device_name(0))'
mkdir "$out"
export TORCHINDUCTOR_CACHE_DIR="$out/inductor-cache"
echo "START $SLURM_JOB_ID $(date -u +%FT%TZ) $out"
common=(--device cuda --precision fp32 --tf32 off --model-kind student --model-name efficientnet_b0
  --ckpt "$ckpt" --img-size 224 --batch-sizes 1 --warmup 20 --iters 100 --seed 0
  --memory-scope torch_allocator --results-root "$out")
"$py" -u -m semdefect.bench.harness "${common[@]}" --backend eager --run-name eager_fp32
"$py" -u - "${common[@]}" --backend compile --compile-mode default --run-name compiled_fp32 \
  --parity-against-eager --parity-split val --parity-n 64 --parity-batch-size 1 \
  --parity-min-top1 1.0 --parity-atol 0.001 <<'PYBENCH'
from semdefect.bench import harness
class StrictCompile(harness.TorchCompileRunner):
    def prepare(self, *args, **kwargs):
        super().prepare(*args, **kwargs)
        if not self.compile_ok:
            raise RuntimeError("Compiled run blocked: " + self.notes_str())
harness.TorchCompileRunner = StrictCompile
raise SystemExit(harness.main())
PYBENCH
test -s "$out/eager_fp32/bench.csv"
test -s "$out/compiled_fp32/bench.csv"
test -s "$out/compiled_fp32/parity.json"
"$py" -u - "$ckpt" "$out" <<'PYVALCOMPILE'
import hashlib, json, os, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from semdefect import CLASS_NAMES
from semdefect.common.metrics import classification_report
from semdefect.common.paths import REAL_CSV, REAL_DATA_ROOT, SPLIT_FILE
from semdefect.data.dataset import CarinthiaDataset, build_transforms
from semdefect.bench.harness import load_model
from semdefect.bench.backends import TorchEagerRunner, TorchCompileRunner

ckpt, out = sys.argv[1], Path(sys.argv[2])
assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0)

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
ds = CarinthiaDataset(REAL_CSV, REAL_DATA_ROOT, split_file=SPLIT_FILE, split="val",
                     transform=build_transforms(224, train=False), crop_right_px=4)
assert len(ds) == 688 and len(set(ds.file_names)) == 688, "Validation split mismatch"
loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
runners = {"eager_fp32": TorchEagerRunner(precision="fp32"), "compiled_fp32": TorchCompileRunner(precision="fp32", mode="default")}
for p, runner in runners.items():
    model = load_model("efficientnet_b0", ckpt, kind="student", img_size=224)
    runner.prepare(model, 1, 224, "cuda:0")
    if p == "compiled_fp32" and not runner.compile_ok:
        raise RuntimeError("Compiled validation blocked: " + runner.notes_str())
labels, per_mode = [], {p:[] for p in runners}
for x,y in loader:
    labels.append(y)
    x = x.to("cuda:0")
    for p,runner in runners.items():
        per_mode[p].append(runner.run(x).float().cpu())
y=torch.cat(labels)
logits={p:torch.cat(items) for p,items in per_mode.items()}
assert len(y)==688 and all(x.shape==(688,6) and torch.isfinite(x).all() for x in logits.values())
pred={p:x.argmax(dim=-1) for p,x in logits.items()}
scores={p:classification_report(y.numpy(), a.numpy(), 6, list(CLASS_NAMES)).as_dict() for p,a in pred.items()}
diff=(logits["eager_fp32"]-logits["compiled_fp32"]).abs()
different=(pred["eager_fp32"]!=pred["compiled_fp32"]).nonzero().flatten().tolist()
summary={"split":"val","n":len(y),"batch_size":1,"heldout_read":False,
         "job_id":os.environ.get("SLURM_JOB_ID"),"gpu":torch.cuda.get_device_name(0),
         "torch":torch.__version__,"cuda":torch.version.cuda,
         "tf32_matmul":torch.backends.cuda.matmul.allow_tf32,"tf32_cudnn":torch.backends.cudnn.allow_tf32,
         "checkpoint_sha256":hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(),
         "split_sha256":hashlib.sha256(Path(SPLIT_FILE).read_bytes()).hexdigest(),
         "results":scores,"top1_agreement":1-len(different)/len(y),
         "prediction_changes":[{"validation_row":i,"label":int(y[i]),"eager_fp32":int(pred["eager_fp32"][i]),
                                 "compiled_fp32":int(pred["compiled_fp32"][i])} for i in different],
         "max_abs_logit_diff":float(diff.max()),"mean_abs_logit_diff":float(diff.mean()),
         "abs_tolerance":0.001,"inductor_compile_ok":runners["compiled_fp32"].compile_ok}
(out/"validation_comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
for p,s in scores.items():
    print(f"{p}: 4-class F1 {s['macro_f1_4']:.6f}; 6-class F1 {s['macro_f1']:.6f}; accuracy {s['accuracy']:.6f}")
    print("rare classes:", {k:s["per_class"][k] for k in ("c2","c5")})
print(f"Matched {len(y)-len(different)}/{len(y)}; max abs logit diff {float(diff.max()):.6f}")
PYVALCOMPILE
echo "FINISH $SLURM_JOB_ID $(date -u +%FT%TZ) $out"
