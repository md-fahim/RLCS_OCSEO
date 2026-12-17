#!/usr/bin/env bash
# Submit an OLMo-3 DA-OCSEO run on Juno.
#   bash slurm/submit.sh <grpo|da_masked>           full run: 2 H200 nodes, 500 steps, chained jobs
#   bash slurm/submit.sh <grpo|da_masked> --smoke   smoke run: 1 node, 4 steps
# Optional env: EXTRA_ARGS="<launcher overrides>", RUN_DIR=<reuse a run dir>.
set -eo pipefail

ARM="${1:-}"
case "$ARM" in
    grpo|da_masked) ;;
    *) echo "usage: bash slurm/submit.sh <grpo|da_masked> [--smoke]" >&2; exit 2 ;;
esac
MODE="${2:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TS="$(date +%Y%m%d.%H%M%S)"

if [ "$MODE" = "--smoke" ]; then
    RUN_DIR="${RUN_DIR:-$HOME/scratch/ocseo_olmo3_smoke/${ARM}/${TS}}"
    SCRIPT="$REPO/slurm/ocseo_olmo3_smoke.sbatch"
    NAME="ocseo-smoke-${ARM}"
elif [ -z "$MODE" ]; then
    RUN_DIR="${RUN_DIR:-$HOME/scratch/ocseo_olmo3/${ARM}/${TS}}"
    SCRIPT="$REPO/slurm/ocseo_olmo3_h200.sbatch"
    NAME="ocseo-${ARM}"
else
    echo "unknown option '$MODE' (only --smoke)" >&2
    exit 2
fi

mkdir -p "$RUN_DIR/slurm"
echo "run dir: $RUN_DIR"
JOB=$(sbatch --parsable --job-name="$NAME" --output="$RUN_DIR/slurm/%x-%j.out" \
    --export=ALL,REPO="$REPO",ARM="$ARM",RUN_DIR="$RUN_DIR",CHAIN_INDEX=0,PREV_START_STEP=-1,STALLS=0 \
    "$SCRIPT")
echo "submitted job $JOB ($NAME); log: $RUN_DIR/slurm/${NAME}-${JOB}.out"
