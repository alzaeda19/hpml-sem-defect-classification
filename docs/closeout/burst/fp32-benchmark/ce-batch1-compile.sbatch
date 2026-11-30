#!/usr/bin/env bash
#SBATCH --job-name=hpml-sem-ce-batch1-compile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=sem-ce-batch1-compile-%j.log
set -euo pipefail
umask 077
base="${SCRATCH:?Missing Burst scratch}/hpml-sem-stage-2026-11-23"
py="$SCRATCH/venvs/semdefect/bin/python"
out="$base/ce-batch1-compile-${SLURM_JOB_ID:?Run through sbatch}"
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
echo "FINISH $SLURM_JOB_ID $(date -u +%FT%TZ) $out"
