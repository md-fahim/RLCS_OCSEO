#!/usr/bin/env bash
# Shared helpers for the Juno Slurm jobs. Sourcing this file defines functions only.

# ckpt_step <run_dir>: latest checkpointed step veRL recorded, or 0.
ckpt_step() {
    local f="$1/latest_checkpointed_iteration.txt"
    if [ -s "$f" ]; then
        tr -dc '0-9' < "$f"
        echo
    else
        echo 0
    fi
}

# chain_decision <run_dir> <total_steps> <prev_start_step> <stalls> <chain_index> <max_chain>
# Prints one of run|finished|stalled|chain_limit, then "stalls=<n>".
#   finished     latest checkpoint >= total_steps
#   chain_limit  this job is the max_chain-th successor (guards against an endless chain)
#   stalled      two jobs in a row ended without a new checkpoint (e.g. a crash before step N*save)
# The first job (chain_index 0) always counts as progress.
chain_decision() {
    local run_dir="$1" total="$2" prev="$3" stalls="$4" idx="$5" max_chain="$6"
    local step
    step="$(ckpt_step "$run_dir")"
    if [ "$idx" -eq 0 ] || [ "$step" -gt "$prev" ]; then
        stalls=0
    else
        stalls=$((stalls + 1))
    fi
    if [ "$step" -ge "$total" ]; then
        echo finished
    elif [ "$idx" -ge "$max_chain" ]; then
        echo chain_limit
    elif [ "$stalls" -ge 2 ]; then
        echo stalled
    else
        echo run
    fi
    echo "stalls=$stalls"
}

# cfg_value <config.yaml> <key>: one top-level key of a YAML config.
cfg_value() {
    python - "$1" "$2" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1])).get(sys.argv[2], ""))
PY
}

# ray_up: start a Ray head on the job's first node and a worker on every other node,
# wait until all GPUs registered, export RAY_ADDRESS. Ray processes run as background srun steps.
ray_up() {
    local nodes head head_ip port=6379 gpus_per_node="${RAY_GPUS_PER_NODE:-2}"
    mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    head="${nodes[0]}"
    head_ip="$(srun --nodes=1 --ntasks=1 --overlap -w "$head" hostname --ip-address | awk '{print $1}')"
    export RAY_ADDRESS="${head_ip}:${port}"
    srun --nodes=1 --ntasks=1 --overlap -w "$head" \
        ray start --head --node-ip-address="$head_ip" --port="$port" --include-dashboard=false \
        --num-gpus="$gpus_per_node" --num-cpus="$SLURM_CPUS_PER_TASK" --block &
    sleep 10
    local n
    for n in "${nodes[@]:1}"; do
        srun --nodes=1 --ntasks=1 --overlap -w "$n" \
            ray start --address="$RAY_ADDRESS" --num-gpus="$gpus_per_node" --num-cpus="$SLURM_CPUS_PER_TASK" --block &
    done
    local want=$(( gpus_per_node * ${#nodes[@]} )) waited=0 have=0
    while [ "$waited" -lt 300 ]; do
        have="$(python - <<'PY' 2>/dev/null
import ray
ray.init(address="auto", logging_level="ERROR")
print(int(ray.cluster_resources().get("GPU", 0)))
PY
)"
        if [ "${have:-0}" -ge "$want" ]; then
            echo "[ray_up] ${have} GPUs on ${#nodes[@]} node(s); RAY_ADDRESS=${RAY_ADDRESS}"
            return 0
        fi
        sleep 10
        waited=$((waited + 10))
    done
    echo "[ray_up] only ${have:-0}/${want} GPUs registered after 300 s" >&2
    return 1
}

# ray_down: stop Ray on every node of the job (best effort).
ray_down() {
    srun --overlap --ntasks-per-node=1 ray stop --force >/dev/null 2>&1 || true
}

# job_env: environment shared by every job (venv, caches, CUDA). Call from a job script.
job_env() {
    module load cuda/12.6 2>/dev/null || true
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
    # shellcheck disable=SC1091
    source "${OCSEO_VENV:-$HOME/work/envs/ocseo}/bin/activate"
    export HF_HOME="${HF_HOME:-$HOME/work/hf}"
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_${SLURM_JOB_ID:-$$}}"
}
