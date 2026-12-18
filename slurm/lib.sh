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

# ray_tmpdir / ray_port: per-job values (never inherited from a predecessor job's environment).
ray_tmpdir() { echo "/tmp/ray_${SLURM_JOB_ID:-$$}"; }
ray_port() { echo $(( 20000 + ${SLURM_JOB_ID:-$$} % 10000 )); }

# ray_up: start a Ray head on the job's first node and a worker on every other node,
# wait until all GPUs registered, export RAY_ADDRESS. Ray processes run as background srun steps.
ray_up() {
    local nodes head head_ip port gpus_per_node="${RAY_GPUS_PER_NODE:-2}" tmp
    port="$(ray_port)"
    tmp="$(ray_tmpdir)"
    mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    head="${nodes[0]}"
    head_ip="$(srun --nodes=1 --ntasks=1 --overlap -w "$head" hostname --ip-address | awk '{print $1}')"
    export RAY_ADDRESS="${head_ip}:${port}"
    srun --nodes=1 --ntasks=1 --overlap -w "$head" \
        ray start --head --node-ip-address="$head_ip" --port="$port" --include-dashboard=false --temp-dir="$tmp" \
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

# ray_down: stop Ray on every node of the job and delete its temp dir there (Ray's session
# logs record the runtime env, which includes the W&B key). Best effort.
ray_down() {
    local tmp
    tmp="$(ray_tmpdir)"
    srun --overlap --ntasks-per-node=1 bash -c "ray stop --force >/dev/null 2>&1; rm -rf '$tmp'" >/dev/null 2>&1 || true
}

# peak_mib <nvidia-smi csv>: largest memory.used value (MiB), compared as numbers.
peak_mib() {
    awk -F', ' 'NR>1 {v=$3; gsub(/ MiB/,"",v); v=v+0; if (v>m) m=v} END {print m+0}' "$1"
}

# wandb_check: if the W&B API is unreachable from this node, log offline (sync later with `wandb sync`).
wandb_check() {
    local url="${OCSEO_WANDB_URL:-https://api.wandb.ai}"
    if curl -s -m 10 -o /dev/null "$url"; then
        echo "[wandb] ${url} reachable"
    else
        echo "[wandb] ${url} unreachable from $(hostname); logging offline (WANDB_MODE=offline)" >&2
        export WANDB_MODE=offline
    fi
}

# finish_run <run_dir> <arm> <dest_root>: end-of-run steps, safe to call more than once.
#   marks the log finished (once), prunes to best + latest, copies logs and the best checkpoint
#   (the latest if pruning left no record) to <dest_root>/<arm>/<run tag>/.
finish_run() {
    local run_dir="$1" arm="$2" dest_root="$3" best dest
    grep -qx "=== ${arm} exit 0 ===" "${run_dir}/train_log.txt" 2>/dev/null || \
        echo "=== ${arm} exit 0 ===" >> "${run_dir}/train_log.txt"
    if [ ! -f "${run_dir}/pruned_checkpoints.json" ]; then
        if [ -n "${OCSEO_PRUNE:-}" ]; then
            $OCSEO_PRUNE || echo "[finish] prune refused; keeping all checkpoints in ${run_dir}"
        else
            python scripts/prune_checkpoints.py --log "${run_dir}/train_log.txt" --name "$arm" --run-dir "$run_dir" \
                || echo "[finish] prune refused; keeping all checkpoints in ${run_dir}"
        fi
    fi
    if [ -f "${run_dir}/pruned_checkpoints.json" ]; then
        best="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['best_step'])" "${run_dir}/pruned_checkpoints.json")"
    else
        best="$(ckpt_step "$run_dir")"
    fi
    dest="${dest_root}/${arm}/$(basename "$run_dir")"
    mkdir -p "$dest"
    local item
    for item in train_log.txt metrics.jsonl tensorboard_log config.yaml wandb_run_id.txt pruned_checkpoints.json \
                latest_checkpointed_iteration.txt; do
        if [ -e "${run_dir}/${item}" ]; then rsync -a "${run_dir}/${item}" "$dest/"; fi
    done
    if [ -d "${run_dir}/global_step_${best}" ]; then rsync -a "${run_dir}/global_step_${best}" "$dest/"; fi
    echo "[finish] ${arm}: best global_step_${best} and logs in ${dest}"
}

# job_env: environment shared by every job (venv, caches, CUDA). Call from a job script.
job_env() {
    module load cuda/12.6 2>/dev/null || true
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
    # shellcheck disable=SC1091
    source "${OCSEO_VENV:-$HOME/work/envs/ocseo}/bin/activate"
    export HF_HOME="${HF_HOME:-$HOME/work/hf}"
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    RAY_TMPDIR="$(ray_tmpdir)"
    export RAY_TMPDIR
    # Triton (vLLM's compiler) gcc-builds a helper that includes Python.h; the nodes lack python3.11-devel,
    # so use the headers of a standalone CPython 3.11 (installed by setup_env.sbatch via uv).
    local inc="${OCSEO_PY_INCLUDE:-$(ls -d "$HOME"/work/uv-python/cpython-3.11*/include/python3.11 2>/dev/null | head -1)}"
    if [ ! -f "$inc/Python.h" ]; then
        echo "job_env: Python.h not found (OCSEO_PY_INCLUDE='$inc'); rerun setup_env.sbatch" >&2
        return 1
    fi
    export CPATH="$inc${CPATH:+:$CPATH}"
    # NCCL P2P/CUMEM between the socket-separated GPUs (topology SYS) deadlocked the FSDP2 broadcast; use SHM.
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
}
