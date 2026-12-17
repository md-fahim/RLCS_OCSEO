"""Import every module the OLMo-3 OCSEO training path reaches, to guard the vendored-veRL trim.

On the GPU env all modules must import. On a CPU-only env, a module whose import fails only
because a GPU-only package (vllm, flash_attn, sglang, ...) is missing is reported as `skip`;
any other failure is an error.

Usage:  python scripts/check_verl_imports.py      (exit 0 and "ok <n> modules" on success)
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "third_party" / "verl"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

MODULES = [
    "verl.trainer.main_ppo",
    "verl.trainer.ppo.ray_trainer",
    "verl.trainer.ppo.core_algos",
    "verl.workers.fsdp_workers",
    "verl.workers.actor.dp_actor",
    "verl.workers.rollout.vllm_rollout",
    "verl.utils.tracking",
    "verl.utils.checkpoint.fsdp_checkpoint_manager",
    "verl.models.transformers.monkey_patch",
    "verl.models.registry",
    "src.self_distill_main",
    "src.ocseo.actor",
    "src.ocseo.core",
    "src.ocseo.contexts",
    "src.verl_reward",
]
GPU_ONLY = {"vllm", "flash_attn", "sglang", "triton", "flashinfer", "liger_kernel", "apex", "transformer_engine",
            "megatron", "mbridge", "cupy", "nvtx"}


def main() -> int:
    ok, skipped, failed = 0, [], []
    for name in MODULES:
        try:
            importlib.import_module(name)
            ok += 1
        except ModuleNotFoundError as e:
            root = (e.name or "").split(".")[0]
            if root in GPU_ONLY:
                skipped.append(f"skip {name}: {root} missing")
            else:
                failed.append(f"FAIL {name}: {e!r}\n{traceback.format_exc()}")
        except ValueError as e:
            # veRL's rollout package raises this when vLLM is absent (CPU env).
            if "vllm version None" in str(e):
                skipped.append(f"skip {name}: vllm missing")
            else:
                failed.append(f"FAIL {name}: {e!r}\n{traceback.format_exc()}")
        except Exception as e:  # noqa: BLE001
            failed.append(f"FAIL {name}: {e!r}\n{traceback.format_exc()}")
    for line in skipped + failed:
        print(line)
    if failed:
        return 1
    print(f"ok {ok} modules ({len(skipped)} skipped for missing GPU-only packages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
