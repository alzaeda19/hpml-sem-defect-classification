#!/usr/bin/env bash
#SBATCH --job-name=hpml-sem-ce-ablation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=sem-ce-ablation-%j.log
set -euo pipefail
umask 077
base="${SCRATCH:?Missing Burst scratch}/hpml-sem-stage-2026-11-23"
py="$SCRATCH/venvs/semdefect/bin/python"
out="$base/ce-ablation-${SLURM_JOB_ID:?Run through sbatch}"
cd "$base/restored-repo"
test "$(git rev-parse HEAD)" = 7b8a6aa406ed56c7f135c949b35459073794f64e
git diff --quiet HEAD --
ckpt=results/semdefect_diag_20261123_seed42_j41659_student_ce/best.pt
printf '%s  %s\n' 7238c91fd226834afe1cd1606fb9bdf6a5e63728ab35eb637167cedc5799129a "$ckpt" | sha256sum -c -
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$SCRATCH/hf_cache" TORCH_HOME="$SCRATCH/torch_cache" HF_HUB_OFFLINE=1
"$py" -c 'import torch; assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
mkdir "$out"
echo "START $SLURM_JOB_ID $(date -u +%FT%TZ) $out"
common=(--backend eager --device cuda --tf32 off --model-kind student --model-name efficientnet_b0
  --ckpt "$ckpt" --img-size 224 --batch-sizes 1,2,4,8,16,32,64 --warmup 20 --iters 100 --seed 0
  --memory-scope torch_allocator --results-root "$out")
run() {
  local name=$1 precision=$2 atol=$3; shift 3
  echo "BEGIN $name"
  local -a parity=()
  if [[ "$precision" == bf16 ]]; then
    parity=(--parity-against-eager --parity-split val --parity-n 64 --parity-min-top1 0.99 --parity-atol "$atol")
  fi
  "$py" -u -m semdefect.bench.harness "${common[@]}" --run-name "$name" \
    --precision "$precision" "${parity[@]}" "$@"
  test -s "$out/$name/bench.csv"
  if [[ "$precision" == bf16 ]]; then
    test -s "$out/$name/parity.json"
  fi
}
run fp32_contiguous fp32 0.001
run fp32_channels_last fp32 0.001 --channels-last
run bf16_contiguous bf16 0.1
run bf16_channels_last bf16 0.1 --channels-last
echo "FINISH $SLURM_JOB_ID $(date -u +%FT%TZ) $out"
