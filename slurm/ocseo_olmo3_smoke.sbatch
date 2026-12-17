#!/usr/bin/env bash
#SBATCH --account=xdu
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=04:00:00
#
# Smoke test: the full OLMo-3 setup on one node x 2 H200 for 4 steps; no eval, no checkpoints,
# no W&B, no chaining. Samples GPU memory every 30 s into $RUN_DIR/gpu_mem.csv.
# Submit with `bash slurm/submit.sh <grpo|da_masked> --smoke` (sets REPO, ARM, RUN_DIR).
set -eo pipefail

: "${REPO:?}" "${ARM:?}" "${RUN_DIR:?}"
EXTRA_ARGS=${EXTRA_ARGS:-}
cd "$REPO"
# shellcheck disable=SC1091
source slurm/lib.sh
job_env

CONFIG="configs/math_deepmath_ocseo_olmo3_smoke/olmo3_7b_think_${ARM}.yaml"
mkdir -p "$RUN_DIR"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv -l 30 > "${RUN_DIR}/gpu_mem.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true; ray_down' EXIT
ray_up

START_TS=$(date +%s)
# shellcheck disable=SC2086
bash scripts/_run_verl.sh "$CONFIG" "run_dir=${RUN_DIR}" $EXTRA_ARGS
echo "[smoke] wall seconds: $(( $(date +%s) - START_TS ))"
echo "[smoke] peak GPU MiB: $(awk -F', ' 'NR>1 {gsub(/ MiB/,"",$3); if ($3>m) m=$3} END {print m}' "${RUN_DIR}/gpu_mem.csv")"
