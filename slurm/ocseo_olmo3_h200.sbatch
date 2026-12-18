#!/usr/bin/env bash
#SBATCH --account=xdu
#SBATCH --partition=h200
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=2-00:00:00
#
# One link of the OLMo-3 DA-OCSEO training chain on 4 Juno H200 nodes x 2 GPUs.
# Submit with `bash slurm/submit.sh <grpo|da_masked>`; it sets these variables:
#   REPO, ARM, RUN_DIR, CHAIN_INDEX (0 for the first job), PREV_START_STEP (-1), STALLS (0)
# Optional: EXTRA_ARGS (extra launcher/hydra overrides, space-separated), MAX_CHAIN (default 12).
#
# Each job submits its successor first (afterany dependency), so the run survives the 2-day
# limit; the successor resumes from the latest checkpoint. When the run reaches its
# total_training_steps the job cancels the successor, prunes checkpoints (best + latest) and
# copies the logs and the best checkpoint to ~/work/ocseo/results/<arm>/<run tag>/ (finish_run).
set -eo pipefail

: "${REPO:?}" "${ARM:?}" "${RUN_DIR:?}"
CHAIN_INDEX=${CHAIN_INDEX:-0}
PREV_START_STEP=${PREV_START_STEP:--1}
STALLS=${STALLS:-0}
MAX_CHAIN=${MAX_CHAIN:-12}
EXTRA_ARGS=${EXTRA_ARGS:-}

cd "$REPO"
# shellcheck disable=SC1091
source slurm/lib.sh
job_env || exit 1

CONFIG="configs/math_deepmath_ocseo_olmo3/olmo3_7b_think_${ARM}.yaml"
TOTAL=$(cfg_value "$CONFIG" total_training_steps)
echo "[chain] job ${SLURM_JOB_ID} arm=${ARM} index=${CHAIN_INDEX} run_dir=${RUN_DIR} total=${TOTAL}"

mapfile -t DECISION < <(chain_decision "$RUN_DIR" "$TOTAL" "$PREV_START_STEP" "$STALLS" "$CHAIN_INDEX" "$MAX_CHAIN")
NEW_STALLS="${DECISION[1]#stalls=}"
RESULTS="$HOME/work/ocseo/results"
if [ "${DECISION[0]}" = "finished" ]; then
    echo "[chain] run already at step $(ckpt_step "$RUN_DIR"); finishing (idempotent), not training"
    finish_run "$RUN_DIR" "$ARM" "$RESULTS"
    exit 0
elif [ "${DECISION[0]}" != "run" ]; then
    echo "[chain] ${DECISION[0]} at step $(ckpt_step "$RUN_DIR"); not training, not resubmitting"
    exit 0
fi

START=$(ckpt_step "$RUN_DIR")
NEXT_ID=$(sbatch --parsable --job-name="$SLURM_JOB_NAME" --output="${RUN_DIR}/slurm/%x-%j.out" \
    --dependency=afterany:$SLURM_JOB_ID \
    --export=ALL,REPO="$REPO",ARM="$ARM",RUN_DIR="$RUN_DIR",CHAIN_INDEX=$((CHAIN_INDEX + 1)),PREV_START_STEP="$START",STALLS="$NEW_STALLS" \
    "$REPO/slurm/ocseo_olmo3_h200.sbatch")
echo "[chain] successor ${NEXT_ID} queued (afterany:${SLURM_JOB_ID})"

trap ray_down EXIT
wandb_check
ray_up

if [ "$START" -gt 0 ]; then
    RUN_ARG="resume_dir=${RUN_DIR}"
else
    RUN_ARG="run_dir=${RUN_DIR}"
fi
# shellcheck disable=SC2086
set +e
bash scripts/_run_verl.sh "$CONFIG" "$RUN_ARG" $EXTRA_ARGS
RC=$?
set -e
END=$(ckpt_step "$RUN_DIR")
echo "[chain] launcher exit ${RC}; checkpoint ${START} -> ${END}"

# Finish once the run reached its step count, even if teardown returned non-zero.
if [ "$END" -ge "$TOTAL" ]; then
    scancel "$NEXT_ID" || true
    finish_run "$RUN_DIR" "$ARM" "$RESULTS"
    RC=0
fi
exit "$RC"
