#!/usr/bin/env bash
#SBATCH --account=xdu
#SBATCH --partition=h200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=2-00:00:00
#
# One link of the OLMo-3 DA-OCSEO training chain on 2 Juno H200 nodes x 2 GPUs.
# Submit with `bash slurm/submit.sh <grpo|da_masked>`; it sets these variables:
#   REPO, ARM, RUN_DIR, CHAIN_INDEX (0 for the first job), PREV_START_STEP (-1), STALLS (0)
# Optional: EXTRA_ARGS (extra launcher/hydra overrides, space-separated), MAX_CHAIN (default 12).
#
# Each job submits its successor first (afterany dependency), so the run survives the 2-day
# limit; the successor resumes from the latest checkpoint. When the run reaches its
# total_training_steps the job cancels the successor, prunes checkpoints (best + latest) and
# copies the kept results to ~/work/ocseo/results/<arm>/<run tag>/.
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
job_env

CONFIG="configs/math_deepmath_ocseo_olmo3/olmo3_7b_think_${ARM}.yaml"
TOTAL=$(cfg_value "$CONFIG" total_training_steps)
echo "[chain] job ${SLURM_JOB_ID} arm=${ARM} index=${CHAIN_INDEX} run_dir=${RUN_DIR} total=${TOTAL}"

mapfile -t DECISION < <(chain_decision "$RUN_DIR" "$TOTAL" "$PREV_START_STEP" "$STALLS" "$CHAIN_INDEX" "$MAX_CHAIN")
NEW_STALLS="${DECISION[1]#stalls=}"
if [ "${DECISION[0]}" != "run" ]; then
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

if [ "$RC" -eq 0 ] && [ "$END" -ge "$TOTAL" ]; then
    echo "=== ${ARM} exit 0 ===" >> "${RUN_DIR}/train_log.txt"
    scancel "$NEXT_ID" || true
    python scripts/prune_checkpoints.py --log "${RUN_DIR}/train_log.txt" --name "$ARM" --run-dir "$RUN_DIR" || \
        echo "[chain] prune refused; all checkpoints kept"
    DEST="$HOME/work/ocseo/results/${ARM}/$(basename "$RUN_DIR")"
    mkdir -p "$DEST"
    for item in train_log.txt metrics.jsonl tensorboard_log config.yaml wandb_run_id.txt pruned_checkpoints.json \
                latest_checkpointed_iteration.txt; do
        [ -e "${RUN_DIR}/${item}" ] && rsync -a "${RUN_DIR}/${item}" "$DEST/"
    done
    for d in "${RUN_DIR}"/global_step_*; do
        [ -d "$d" ] && rsync -a "$d" "$DEST/"
    done
    echo "[chain] finished; results in ${DEST}"
fi
exit "$RC"
