#!/usr/bin/env bash
#SBATCH --account=xdu
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=ocseo-setup
#SBATCH --output=%x-%j.out
#
# One-time environment build on a compute node (login nodes are not for heavy work):
#   1. venv in ~/work/envs/ocseo from requirements-ocseo-gpu.txt (Python 3.11)
#   3. download allenai/Olmo-3-7B-Think into HF_HOME=~/work/hf
#   4. download the train/val parquet (solution traces stripped in memory) into ~/work/ocseo/data/verl
#   5. link <repo>/data -> ~/work/ocseo/data
#   6. check that vLLM can load Olmo3ForCausalLM (last, so 3-5 still run if it fails)
# Submit from the repo root: sbatch slurm/setup_env.sbatch
set -eo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
[ -f slurm/lib.sh ] || { echo "submit from the repo root" >&2; exit 1; }

module load cuda/12.6 2>/dev/null || true
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
VENV="${OCSEO_VENV:-$HOME/work/envs/ocseo}"
export HF_HOME="$HOME/work/hf"
DATA="$HOME/work/ocseo/data"
mkdir -p "$(dirname "$VENV")" "$HF_HOME" "$DATA/verl"
export PIP_CACHE_DIR="$HOME/work/pip-cache"
export TMPDIR="${TMPDIR:-/tmp}"

echo "== 1. venv: $VENV"
if [ ! -x "$VENV/bin/python" ]; then
    /usr/bin/python3.11 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel setuptools packaging ninja
grep -v '^flash-attn' requirements-ocseo-gpu.txt > "$TMPDIR/ocseo-reqs.txt"
python -m pip install -r "$TMPDIR/ocseo-reqs.txt"
# flash-attn's setup downloads its prebuilt wheel into the cwd and renames it into the build dir;
# both must be on one filesystem (Errno 18 otherwise), so install it from a /tmp cwd without the cache.
FA_REQ="$(grep '^flash-attn' requirements-ocseo-gpu.txt)"
FA_TMP="$(mktemp -d /tmp/fa_build.XXXXXX)"
(cd "$FA_TMP" && TMPDIR="$FA_TMP" python -m pip install --no-cache-dir --no-build-isolation "$FA_REQ")
rm -rf "$FA_TMP"
python -c "import torch, vllm, flash_attn, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'vllm', vllm.__version__, 'transformers', transformers.__version__)"
# Python 3.11 headers for Triton's gcc-built helper (nodes lack python3.11-devel); job_env puts them on CPATH.
pip install -q uv
UV_PYTHON_INSTALL_DIR="$HOME/work/uv-python" uv python install 3.11
ls "$HOME"/work/uv-python/cpython-3.11*/include/python3.11/Python.h

echo "== 3. model"
HF_HUB_OFFLINE=0 python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("allenai/Olmo-3-7B-Think", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
print("model at", p)
PY

echo "== 4. data"
HF_HUB_OFFLINE=0 python scripts/download_data.py --dst "$DATA/verl"

echo "== 5. data link"
if [ -L data ] || [ ! -e data ]; then
    ln -sfn "$DATA" data
    echo "data -> $(readlink data)"
else
    echo "refusing to replace real directory $REPO/data; move it and link data -> $DATA" >&2
    exit 1
fi
echo "== 6. vLLM Olmo3 support"
python - <<'PY'
from vllm import ModelRegistry
archs = ModelRegistry.get_supported_archs()
if "Olmo3ForCausalLM" not in archs:
    raise SystemExit("vLLM lacks Olmo3ForCausalLM: bump the vllm pin (see plan Task 9)")
print("vllm olmo3 ok")
PY

echo "== setup done"
