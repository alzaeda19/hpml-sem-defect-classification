#!/usr/bin/env bash
#SBATCH --job-name=hpml-sem-fp32-matched
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=sem-fp32-matched-%j.log

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Run through sbatch, not on a login node}"
: "${SCRATCH:?Missing NYU scratch}"
base="$SCRATCH/hpml-sem-stage-2026-11-23"
repo="$base/restored-repo"
py="$SCRATCH/venvs/semdefect/bin/python"
tag=semdefect_diag_20261123_seed42_j41659
out="$base/fp32-matched-$SLURM_JOB_ID"
cd "$repo"
[[ -x "$py" && "$(git rev-parse HEAD)" == 7b8a6aa406ed56c7f135c949b35459073794f64e ]] || { echo 'Expected project checkout or Python missing' >&2; exit 2; }
git diff --quiet HEAD -- || { echo 'Tracked checkout has changes' >&2; exit 2; }
teacher="results/${tag}_teacher/best.pt"
ce="results/${tag}_student_ce/best.pt"
kd="results/${tag}_student_kd/best.pt"
[[ -s "$teacher" && -s "$ce" && -s "$kd" ]] || { echo 'Missing a job 41659 checkpoint' >&2; exit 2; }
printf '%s  %s\n' \
  7238c91fd226834afe1cd1606fb9bdf6a5e63728ab35eb637167cedc5799129a "$ce" \
  2dc7cd35c5523ce75163a511b44801ca73cbb6c4298e0a2cf04bcfaa649b4308 "$kd" | sha256sum -c -
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$SCRATCH/hf_cache" TORCH_HOME="$SCRATCH/torch_cache" HF_HUB_OFFLINE=1
"$py" -c 'import torch; assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name(0); print(torch.cuda.get_device_name(0))'
mkdir "$out"
sha256sum "$teacher" "$ce" "$kd" > "$out/checkpoints.sha256"
git rev-parse HEAD > "$out/revision.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/gpu.csv"
echo "START $SLURM_JOB_ID $(date -u +%FT%TZ) $out"
bench=( "$py" -m semdefect.bench.harness --backend eager --device cuda --precision fp32
  --tf32 off --memory-scope torch_allocator --img-size 224 --batch-sizes 1,2,4,8,16,32,64
  --warmup 20 --iters 100 --seed 0 --results-root "$out" )
"${bench[@]}" --model-kind teacher --model-name dinov2_vitb14 --ckpt "$teacher" --run-name teacher
"${bench[@]}" --model-kind student --model-name efficientnet_b0 --ckpt "$ce" --run-name student_ce
"${bench[@]}" --model-kind student --model-name efficientnet_b0 --ckpt "$kd" --run-name student_kd
for name in teacher student_ce student_kd; do
  test -s "$out/$name/bench.csv"
done
echo "FINISH $SLURM_JOB_ID $(date -u +%FT%TZ) $out"
